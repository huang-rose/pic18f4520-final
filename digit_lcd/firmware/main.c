#include <xc.h>
#include <stdint.h>
#include <stdio.h>
#include "ink_map.h"
#include "img_prep.h"
// 1 = 16x16 2-Layer LeNet-Tiny INT8 CNN (100% N=50), 0 = 8x8 Multi-Scale MLP (88% N=50)
#define USE_CNN_16X16 1

#if USE_CNN_16X16
#include "cnn_run.h"
#else
#include "mlp_run.h"
#endif

// Configuration
#pragma config OSC = INTIO67
#pragma config PWRT = OFF
#pragma config BOREN = ON
#pragma config WDT = OFF
#pragma config PBADEN = OFF
#pragma config LVP = OFF
#pragma config MCLRE = OFF

#define _XTAL_FREQ 8000000UL

// SPI 清除畫面與傳輸延遲設定
#define FAST_CLEAR_SPI_MODE 0x20
#define FAST_CLEAR_DELAY_US 1
#define LCD_SPI_DELAY_US 1

// SPI 模式選擇

// 1 = Hardware SPI，0 = Software SPI
#define USE_HARDWARE_SPI 0

#define SPI_MODE 0x21  // 8 MHz / 16 = 500 kHz

// UART Debug
#define UART_DEBUG 0

// 1 = 輸出資料集封包，0 = 原本展示模式
#define DATASET_EXPORT 1

// 1 = UART 自動清除，0 = 僅使用黑色按鈕清除
#define DATASET_AUTO_CLEAR 0

// LCD 解析度
#define LCD_WIDTH  240
#define LCD_HEIGHT 320

// RGB565
#define BLACK 0x0000
#define WHITE 0xFFFF

// LCD 控制腳位
#define LCD_CS  LATDbits.LATD0
#define LCD_RST LATDbits.LATD1
#define LCD_DC  LATDbits.LATD2

// Touch 控制腳位
#define TOUCH_CS  LATDbits.LATD3
#define TOUCH_IRQ PORTBbits.RB0

// SPI 腳位
#define SPI_SCK  LATCbits.LATC3
#define SPI_MOSI LATCbits.LATC5
#define SPI_MISO PORTCbits.RC4

// 實體按鈕腳位（低電位觸發）
#define BTN_CLEAR   PORTBbits.RB1
#define BTN_PREDICT PORTBbits.RB2

// Touch ADC 校正範圍
#define TOUCH_X_MIN 256
#define TOUCH_X_MAX 3857

#define TOUCH_Y_MIN 311
#define TOUCH_Y_MAX 3727

// LCD 座標反向設定
#define REVERSE_LCD_X 0
#define REVERSE_LCD_Y 0

// 筆刷大小 5x5
#define BRUSH_RADIUS 2

// 筆跡追蹤狀態
int16_t last_x = 0;
int16_t last_y = 0;

uint8_t pen_down = 0;
static uint8_t recognition_complete = 0; // 辨識完成後保留筆跡

// Dirty Rectangle 更新範圍
uint8_t canvas_dirty = 0;

int16_t dirty_x_min;
int16_t dirty_x_max;

int16_t dirty_y_min;
int16_t dirty_y_max;


// Timer2：1 ms 系統時基，與 INT1 / INT2 共用中斷向量
#define BUTTON_DEBOUNCE_MS 20u
#define BTN_IDLE 0u
#define BTN_PRESS 1u
#define BTN_RELEASE 2u
#define EVENT_CLEAR 1u
#define EVENT_PREDICT 2u

static volatile uint32_t system_ticks_ms = 0;
static uint32_t predict_start_ms = 0;
static volatile uint8_t button_events = 0;
static volatile uint8_t clear_state = BTN_IDLE;
static volatile uint8_t predict_state = BTN_IDLE;
static volatile uint8_t clear_count = 0;
static volatile uint8_t predict_count = 0;
static volatile uint8_t clear_high_count = 0;
static volatile uint8_t predict_high_count = 0;
static volatile uint8_t action_busy = 0;

void Timer2_Init(void)
{
    INTCONbits.GIE = 0;
    RCONbits.IPEN = 0;
    INTCONbits.PEIE = 1;
    // 8 MHz / 4，Prescaler 1:16，Postscaler 1:1
    T2CON = 0x02;
    PR2 = 124;
    TMR2 = 0;
    PIR1bits.TMR2IF = 0;
    PIE1bits.TMR2IE = 1;
}

// 每 1 ms 取樣：連續 20 次低電位才接受按下
static void Button_Tick(void)
{
    if(clear_state != BTN_IDLE)
    {
        if(BTN_CLEAR == 0)
        {
            clear_high_count = 0;
            if(clear_state == BTN_PRESS && ++clear_count >= BUTTON_DEBOUNCE_MS)
            {
                button_events |= EVENT_CLEAR;
                clear_state = BTN_RELEASE;
            }
        }
        else
        {
            clear_count = 0;
            if(++clear_high_count >= BUTTON_DEBOUNCE_MS)
            {
                clear_state = BTN_IDLE;
                INTCON3bits.INT1IF = 0;
                INTCON3bits.INT1IE = 1;
                // 避免重新啟用中斷時漏掉剛發生的按下
                if(BTN_CLEAR == 0)
                {
                    INTCON3bits.INT1IE = 0;
                    clear_state = BTN_PRESS;
                    clear_count = 0;
                    clear_high_count = 0;
                }
            }
        }
    }

    if(predict_state != BTN_IDLE)
    {
        if(BTN_PREDICT == 0)
        {
            predict_high_count = 0;
            if(predict_state == BTN_PRESS && ++predict_count >= BUTTON_DEBOUNCE_MS)
            {
                // 運算或清除期間不排入重複辨識事件
                if(!action_busy && clear_state == BTN_IDLE && !(button_events & EVENT_CLEAR))
                    button_events |= EVENT_PREDICT;
                predict_state = BTN_RELEASE;
            }
        }
        else
        {
            predict_count = 0;
            if(++predict_high_count >= BUTTON_DEBOUNCE_MS)
            {
                predict_state = BTN_IDLE;
                INTCON3bits.INT2IF = 0;
                INTCON3bits.INT2IE = 1;
                if(BTN_PREDICT == 0)
                {
                    INTCON3bits.INT2IE = 0;
                    predict_state = BTN_PRESS;
                    predict_count = 0;
                    predict_high_count = 0;
                }
            }
        }
    }
}

void __interrupt() ISR(void)
{
    // INT1：黑色按鈕，下降沿觸發
    if(INTCON3bits.INT1IE && INTCON3bits.INT1IF)
    {
        INTCON3bits.INT1IE = 0;
        INTCON3bits.INT1IF = 0;
        clear_state = BTN_PRESS;
        clear_count = 0;
        clear_high_count = 0;
    }

    // INT2：紅色按鈕，下降沿觸發
    if(INTCON3bits.INT2IE && INTCON3bits.INT2IF)
    {
        INTCON3bits.INT2IE = 0;
        INTCON3bits.INT2IF = 0;
        // 忙碌時忽略此次按下，直到按鈕穩定放開
        predict_state = action_busy ? BTN_RELEASE : BTN_PRESS;
        predict_count = 0;
        predict_high_count = 0;
    }

    if(PIE1bits.TMR2IE && PIR1bits.TMR2IF)
    {
        PIR1bits.TMR2IF = 0;
        system_ticks_ms++;
        Button_Tick();
    }
}

// 8-bit MCU 讀取 32-bit 計數值時暫停中斷，避免讀到不一致的值。
static uint32_t Timer_Now(void)
{
    uint8_t gie = INTCONbits.GIE;
    uint32_t now;
    INTCONbits.GIE = 0;
    now = system_ticks_ms;
    
    if(PIR1bits.TMR2IF) now++;
    INTCONbits.GIE = gie;
    return now;
}

static void Predict_Timer_Start(void)
{
    predict_start_ms = Timer_Now();
}

static uint32_t Predict_Timer_Stop(void)
{
    
    return Timer_Now() - predict_start_ms;
}


// UART 初始化

void UART_Init(void)
{
    TRISCbits.TRISC6 = 1;
    TRISCbits.TRISC7 = 1;

    TXSTA = 0x24;
    RCSTA = 0x90;
    BAUDCON = 0x00;

    SPBRG = 51;  // 8 MHz, BRGH=1, 9600 bps
}


void putch(char data)
{
    while(!PIR1bits.TXIF);

    TXREG = data;
}


// 清除 PuTTY 畫面並顯示系統資訊
static void Terminal_Clear(void)
{
    printf("\x1B[2J\x1B[H");
}

static void Terminal_Banner(void)
{
    printf("================================\r\n");
    printf(" Handwritten Digit Recognition\r\n");
    printf("================================\r\n");
    printf(" MCU   : PIC18F4520\r\n");
#if USE_CNN_16X16
    printf(" Model : 2L LeNet-Tiny INT8 CNN\r\n");
    printf(" Input : 16x16 2-bit Grayscale\r\n\r\n");
#else
    printf(" Model : INT8 MLP\r\n");
    printf(" Input : 8x8 Grayscale\r\n\r\n");
#endif
    printf(" Red Button   : Predict\r\n");
    printf(" Black Button : Clear\r\n");
    printf("================================\r\n");
}


// SPI 初始化

void SPI_Init(void)
{
    LCD_CS = 1;
    TOUCH_CS = 1;

    SSPCON1 = 0x00;

    SPI_SCK = 0;
    SPI_MOSI = 0;

    TRISCbits.TRISC3 = 0;

    TRISCbits.TRISC5 = 0;

    TRISCbits.TRISC4 = 1;

    PIE1bits.SSPIE = 0;
    PIR1bits.SSPIF = 0;

#if USE_HARDWARE_SPI

    // SPI Mode 0
    SSPSTAT = 0x40;

    if(SSPSTATbits.BF)
        (void)SSPBUF;

    SSPCON1 = SPI_MODE;

#endif
}


// SPI 雙向傳輸

uint8_t SPI_Transfer(uint8_t data)
{

#if USE_HARDWARE_SPI

    uint8_t received;

    PIR1bits.SSPIF = 0;

    SSPCON1bits.WCOL = 0;

    SSPBUF = data;

    while(!SSPSTATbits.BF);

    received = SSPBUF;

    PIR1bits.SSPIF = 0;

    return received;

#else

    uint8_t i;
    uint8_t received = 0;

    for(i = 0; i < 8; i++)
    {
        SPI_SCK = 0;

        SPI_MOSI = (data & 0x80) ? 1 : 0;

        __delay_us(2);

        SPI_SCK = 1;

        __delay_us(2);

        received <<= 1;

        if(SPI_MISO)
            received |= 0x01;

        SPI_SCK = 0;

        data <<= 1;
    }

    return received;

#endif
}


// SPI 單向寫入

void SPI_Write(uint8_t data)
{
#if USE_HARDWARE_SPI
    (void)SPI_Transfer(data);
#else
    uint8_t i;
    // LCD 寫入不需要讀取 MISO
    for(i = 0; i < 8; i++)
    {
        SPI_SCK = 0;
        SPI_MOSI = (data & 0x80) ? 1 : 0;
        __delay_us(LCD_SPI_DELAY_US);
        SPI_SCK = 1;
        __delay_us(LCD_SPI_DELAY_US);
        SPI_SCK = 0;
        data <<= 1;
    }
#endif
}


// LCD Command / Data

void LCD_Command(uint8_t cmd)
{
    TOUCH_CS = 1;

    LCD_DC = 0;
    LCD_CS = 0;

    SPI_Write(cmd);

    LCD_CS = 1;
}


void LCD_Data(uint8_t data)
{
    TOUCH_CS = 1;

    LCD_DC = 1;
    LCD_CS = 0;

    SPI_Write(data);

    LCD_CS = 1;
}


void LCD_Data16(uint16_t data)
{
    TOUCH_CS = 1;

    LCD_DC = 1;
    LCD_CS = 0;

    SPI_Write((uint8_t)(data >> 8));
    SPI_Write((uint8_t)data);

    LCD_CS = 1;
}


// LCD Reset

void LCD_Reset(void)
{
    LCD_RST = 1;
    __delay_ms(50);

    LCD_RST = 0;
    __delay_ms(50);

    LCD_RST = 1;
    __delay_ms(150);
}


// LCD 初始化

void LCD_Init(void)
{
    LCD_CS = 1;
    TOUCH_CS = 1;

    LCD_RST = 1;
    LCD_DC = 1;

    TRISD &= 0xF0;

    LCD_Reset();

    // Software Reset
    LCD_Command(0x01);
    __delay_ms(150);


    LCD_Command(0xEF);
    LCD_Data(0x03);
    LCD_Data(0x80);
    LCD_Data(0x02);

    LCD_Command(0xCF);
    LCD_Data(0x00);
    LCD_Data(0xC1);
    LCD_Data(0x30);

    LCD_Command(0xED);
    LCD_Data(0x64);
    LCD_Data(0x03);
    LCD_Data(0x12);
    LCD_Data(0x81);

    LCD_Command(0xE8);
    LCD_Data(0x85);
    LCD_Data(0x00);
    LCD_Data(0x78);

    LCD_Command(0xCB);
    LCD_Data(0x39);
    LCD_Data(0x2C);
    LCD_Data(0x00);
    LCD_Data(0x34);
    LCD_Data(0x02);

    LCD_Command(0xF7);
    LCD_Data(0x20);

    LCD_Command(0xEA);
    LCD_Data(0x00);
    LCD_Data(0x00);


    // Power Control
    LCD_Command(0xC0);
    LCD_Data(0x23);

    LCD_Command(0xC1);
    LCD_Data(0x10);


    // VCOM Control
    LCD_Command(0xC5);
    LCD_Data(0x3E);
    LCD_Data(0x28);

    LCD_Command(0xC7);
    LCD_Data(0x86);


    // Portrait Mode
    LCD_Command(0x36);
    LCD_Data(0x48);


    // RGB565
    LCD_Command(0x3A);
    LCD_Data(0x55);


    // Frame Rate
    LCD_Command(0xB1);
    LCD_Data(0x00);
    LCD_Data(0x18);


    // Display Function
    LCD_Command(0xB6);
    LCD_Data(0x08);
    LCD_Data(0x82);
    LCD_Data(0x27);


    // Gamma
    LCD_Command(0xF2);
    LCD_Data(0x00);

    LCD_Command(0x26);
    LCD_Data(0x01);


    // Sleep Out
    LCD_Command(0x11);
    __delay_ms(150);


    LCD_Command(0x13);


    // Display ON
    LCD_Command(0x29);
    __delay_ms(100);
}


// 設定 LCD 繪圖視窗

void LCD_SetWindow(uint16_t x0,
                   uint16_t y0,
                   uint16_t x1,
                   uint16_t y1)
{
    LCD_Command(0x2A);

    LCD_Data16(x0);
    LCD_Data16(x1);

    LCD_Command(0x2B);

    LCD_Data16(y0);
    LCD_Data16(y1);

    LCD_Command(0x2C);
}


// 填滿指定矩形區域

void LCD_FillRect(int16_t x,
                  int16_t y,
                  int16_t w,
                  int16_t h,
                  uint16_t color)
{
    uint16_t row;
    uint16_t col;

    uint8_t high_byte;
    uint8_t low_byte;

    // 裁切超出螢幕的範圍
    if(x >= LCD_WIDTH || y >= LCD_HEIGHT)
        return;

    if(x < 0)
    {
        w += x;
        x = 0;
    }

    if(y < 0)
    {
        h += y;
        y = 0;
    }

    if(x + w > LCD_WIDTH)
        w = LCD_WIDTH - x;

    if(y + h > LCD_HEIGHT)
        h = LCD_HEIGHT - y;

    if(w <= 0 || h <= 0)
        return;

    high_byte = (uint8_t)(color >> 8);
    low_byte = (uint8_t)color;

    TOUCH_CS = 1;

    LCD_SetWindow(x, y,
                  x + w - 1,
                  y + h - 1);

    LCD_DC = 1;
    LCD_CS = 0;

    for(row = 0; row < h; row++)
    {
        for(col = 0; col < w; col++)
        {
            SPI_Write(high_byte);
            SPI_Write(low_byte);
        }
    }

    LCD_CS = 1;
}



// LCD 全畫面清除

void LCD_Clear(void)
{
    uint16_t row;
    uint16_t col;

    TOUCH_CS = 1;
    LCD_CS = 1;

    LCD_SetWindow(0, 0,
                  LCD_WIDTH - 1,
                  LCD_HEIGHT - 1);

#if USE_HARDWARE_SPI

    SSPCON1 = 0x00;

    SPI_SCK = 0;

    SSPSTAT = 0x40;
    SSPCON1 = FAST_CLEAR_SPI_MODE;

    PIR1bits.SSPIF = 0;

#endif

    LCD_DC = 1;
    LCD_CS = 0;

#if USE_HARDWARE_SPI

    for(row = 0; row < LCD_HEIGHT; row++)
    {
        for(col = 0; col < LCD_WIDTH * 2; col++)
        {
            SSPBUF = 0xFF;

            while(!SSPSTATbits.BF);

            (void)SSPBUF;
        }
    }

#else

    // MOSI 固定為 1，連續送出白色像素
    SPI_MOSI = 1;
    SPI_SCK = 0;

    for(row = 0; row < LCD_HEIGHT; row++)
    {
        for(col = 0; col < LCD_WIDTH * 16; col++)
        {
            SPI_SCK = 1;
            NOP();
            SPI_SCK = 0;
            NOP();

            
        }
    }

#endif

    LCD_CS = 1;

#if USE_HARDWARE_SPI

    // 恢復原本的 Hardware SPI 設定
    SSPCON1 = 0x00;

    SPI_SCK = 0;

    SSPSTAT = 0x40;
    SSPCON1 = SPI_MODE;

    PIR1bits.SSPIF = 0;

#endif

    canvas_dirty = 0;
}
// 清除 Dirty Rectangle 區域

void LCD_ClearDirty(void)
{
    int16_t width;
    int16_t height;

    if(!canvas_dirty)
        return;

    width = dirty_x_max - dirty_x_min + 1;
    height = dirty_y_max - dirty_y_min + 1;

    LCD_FillRect(dirty_x_min,
                 dirty_y_min,
                 width,
                 height,
                 WHITE);

    canvas_dirty = 0;
}


// 繪製筆刷點並更新筆跡範圍

void LCD_DrawPoint(int16_t x, int16_t y)
{
    int16_t x0 = x - BRUSH_RADIUS;
    int16_t x1 = x + BRUSH_RADIUS;

    int16_t y0 = y - BRUSH_RADIUS;
    int16_t y1 = y + BRUSH_RADIUS;

    if(!canvas_dirty)
    {
        dirty_x_min = x0;
        dirty_x_max = x1;

        dirty_y_min = y0;
        dirty_y_max = y1;

        canvas_dirty = 1;
    }

    else
    {
        if(x0 < dirty_x_min)
            dirty_x_min = x0;

        if(x1 > dirty_x_max)
            dirty_x_max = x1;

        if(y0 < dirty_y_min)
            dirty_y_min = y0;

        if(y1 > dirty_y_max)
            dirty_y_max = y1;
    }

    // 同步記錄至 64x64 Bitmap
    Ink_Rect(x0, y0, x1, y1);

    LCD_FillRect(x0,
                 y0,
                 BRUSH_RADIUS * 2 + 1,
                 BRUSH_RADIUS * 2 + 1,
                 BLACK);
}


// Bresenham 直線演算法

void LCD_DrawLine(int16_t x0,
                  int16_t y0,
                  int16_t x1,
                  int16_t y1)
{
    int16_t dx;
    int16_t dy;

    int16_t sx;
    int16_t sy;

    int16_t err;
    int16_t e2;

    uint8_t step = 0;

    dx = x1 - x0;

    if(dx < 0)
        dx = -dx;

    dy = y1 - y0;

    if(dy < 0)
        dy = -dy;

    dy = -dy;

    sx = (x0 < x1) ? 1 : -1;
    sy = (y0 < y1) ? 1 : -1;

    err = dx + dy;

    while(1)
    {
        // 每 3 步繪製一次筆刷點
        if(step == 0)
            LCD_DrawPoint(x0, y0);

        if(x0 == x1 && y0 == y1)
        {
            if(step != 0)
                LCD_DrawPoint(x0, y0);

            break;
        }

        e2 = 2 * err;

        if(e2 >= dy)
        {
            err += dy;
            x0 += sx;
        }

        if(e2 <= dx)
        {
            err += dx;
            y0 += sy;
        }

        step++;

        if(step >= 3)
            step = 0;
    }
}


// Touch 初始化

void Touch_Init(void)
{
    LCD_CS = 1;
    TOUCH_CS = 1;

    TRISBbits.TRISB0 = 1;

    INTCONbits.INT0IE = 0;
}


// 讀取 XPT2046 Touch ADC

uint16_t Touch_ReadADC(uint8_t cmd)
{
    uint8_t high_byte;
    uint8_t low_byte;

    uint16_t value;

    LCD_CS = 1;

    TOUCH_CS = 0;

    __delay_us(2);

    SPI_Transfer(cmd);

    high_byte = SPI_Transfer(0x00);
    low_byte = SPI_Transfer(0x00);

    TOUCH_CS = 1;

    __delay_us(2);

    value = ((uint16_t)high_byte << 8)
            | low_byte;

    // 取出 12-bit ADC 數值
    return (value >> 3) & 0x0FFF;
}


// Median Filter

uint16_t Median3(uint16_t a,
                 uint16_t b,
                 uint16_t c)
{
    uint16_t temp;

    if(a > b)
    {
        temp = a;
        a = b;
        b = temp;
    }

    if(b > c)
    {
        temp = b;
        b = c;
        c = temp;
    }

    if(a > b)
    {
        temp = a;
        a = b;
        b = temp;
    }

    return b;
}


uint16_t Touch_ReadMedian(uint8_t cmd)
{
    uint16_t a;
    uint16_t b;
    uint16_t c;

    // 先讀取一次並捨棄結果
    Touch_ReadADC(cmd);

    a = Touch_ReadADC(cmd);
    b = Touch_ReadADC(cmd);
    c = Touch_ReadADC(cmd);

    return Median3(a, b, c);
}


// 限制數值範圍

int16_t Clamp(int32_t value,
              int16_t min_value,
              int16_t max_value)
{
    if(value < min_value)
        return min_value;

    if(value > max_value)
        return max_value;

    return (int16_t)value;
}


// Touch 座標轉換

void Touch_Convert(uint16_t raw_x,
                   uint16_t raw_y,
                   int16_t *lcd_x,
                   int16_t *lcd_y)
{
    int32_t x;
    int32_t y;

    // Raw Y -> LCD X
    x = ((int32_t)raw_y - TOUCH_Y_MIN)
        * (LCD_WIDTH - 1)
        / (TOUCH_Y_MAX - TOUCH_Y_MIN);

    // Raw X -> LCD Y
    y = ((int32_t)raw_x - TOUCH_X_MIN)
        * (LCD_HEIGHT - 1)
        / (TOUCH_X_MAX - TOUCH_X_MIN);

    if(REVERSE_LCD_X)
        x = (LCD_WIDTH - 1) - x;

    if(REVERSE_LCD_Y)
        y = (LCD_HEIGHT - 1) - y;

    *lcd_x = Clamp(x, 0, LCD_WIDTH - 1);
    *lcd_y = Clamp(y, 0, LCD_HEIGHT - 1);
}


// 讀取有效觸控座標

uint8_t Touch_GetPoint(int16_t *x,
                       int16_t *y)
{
    uint16_t raw_x;
    uint16_t raw_y;

    if(TOUCH_IRQ != 0)
        return 0;

    raw_x = Touch_ReadMedian(0xD0);
    raw_y = Touch_ReadMedian(0x90);

    __delay_us(100);

    if(TOUCH_IRQ != 0)
        return 0;

    // 排除 ADC 極限值
    if(raw_x == 0 || raw_x == 4095 ||
       raw_y == 0 || raw_y == 4095)
    {
        return 0;
    }

    Touch_Convert(raw_x, raw_y, x, y);

    return 1;
}


// 七段顯示器初始化

void SevenSeg_Init(void)
{
    LATD |= 0xF0;
    LATB |= 0x38;

    TRISD &= 0x0F;
    TRISB &= 0xC7;
}


void SevenSeg_Clear(void)
{
    LATD |= 0xF0;
    LATB |= 0x38;
}


// 共陽極七段顯示器：bit 0~6 對應 a~g，0 為點亮
void SevenSeg_Show(uint8_t digit)
{
    static const uint8_t code[10] = {
        0x40, 0x79, 0x24, 0x30, 0x19,
        0x12, 0x02, 0x78, 0x00, 0x10
    };
    uint8_t pattern;

    if(digit > 9) return;
    pattern = code[digit];

    // a~d 對應 RD4~RD7，保留 LCD 控制腳位
    LATD = (LATD & 0x0Fu) | ((pattern & 0x0Fu) << 4);
    // e~g 對應 RB3~RB5，保留其他 PORTB 腳位
    LATB = (LATB & 0xC7u) | ((pattern & 0x70u) >> 1);
}


// 按鈕初始化

void Button_Init(void)
{
    TRISBbits.TRISB1 = 1;
    TRISBbits.TRISB2 = 1;

    // 啟用 PORTB 內部 Pull-up
    INTCON2bits.RBPU = 0;

    INTCON3bits.INT1IE = 0;
    INTCON3bits.INT2IE = 0;
    INTCON2bits.INTEDG1 = 0;
    INTCON2bits.INTEDG2 = 0;
    INTCON3bits.INT1IF = 0;
    INTCON3bits.INT2IF = 0;
}

// LCD 初始化完成後才啟用中斷，避免開機期間誤觸。
static void Button_Enable(void)
{
    INTCON3bits.INT1IF = 0;
    INTCON3bits.INT2IF = 0;
    clear_state = (BTN_CLEAR == 0) ? BTN_RELEASE : BTN_IDLE;
    predict_state = (BTN_PREDICT == 0) ? BTN_RELEASE : BTN_IDLE;
    INTCON3bits.INT1IE = (clear_state == BTN_IDLE);
    INTCON3bits.INT2IE = (predict_state == BTN_IDLE);
    PIR1bits.TMR2IF = 0;
    TMR2 = 0;
    T2CONbits.TMR2ON = 1;
    INTCONbits.GIE = 1;
}


// 共用清除功能：同步清除筆跡、LCD 及七段顯示器
static void Canvas_Clear(void)
{
    pen_down = 0;
    SevenSeg_Clear();
    Terminal_Clear();
    Terminal_Banner();
    printf("Clearing...\r\n");
    Ink_Clear();
    LCD_ClearDirty();
    recognition_complete = 0;
    printf("Ready\r\n");
}

#if DATASET_EXPORT && DATASET_AUTO_CLEAR
// UART Polling：接收 Python 傳送的 C，清除完成後回覆 CLEAR_OK
static void Dataset_Command_Task(void)
{
    uint8_t command;
    if(RCSTAbits.OERR)
    {
        RCSTAbits.CREN = 0;
        RCSTAbits.CREN = 1;
    }
    while(PIR1bits.RCIF)
    {
        if(RCSTAbits.FERR)
        {
            command = RCREG;
            continue;
        }
        command = RCREG;
        if(command == 'C')
        {
            Canvas_Clear();
            printf("CLEAR_OK\r\n");
        }
    }
}
#endif

// 觸控書寫處理

void Touch_Task(void)
{
    int16_t x;
    int16_t y;

    static uint8_t debug_count = 0;

    if(Touch_GetPoint(&x, &y))
    {
        // 首次觸碰時繪製起點
        if(!pen_down)
        {
            pen_down = 1;

            LCD_DrawPoint(x, y);

            if(UART_DEBUG)
                printf("Touch Down\r\n");

            debug_count = 0;
        }

        else if(x != last_x || y != last_y)
        {
            LCD_DrawLine(last_x, last_y, x, y);
        }

        last_x = x;
        last_y = y;

        if(UART_DEBUG)
        {
            if(debug_count == 0)
            {
                printf("LCD X=%u, Y=%u\r\n",
                       (unsigned int)x,
                       (unsigned int)y);
            }

            debug_count++;

            if(debug_count >= 8)
                debug_count = 0;
        }
    }

    else
    {
        if(pen_down)
        {
            pen_down = 0;

            if(UART_DEBUG)
                printf("Touch Up\r\n");
        }
    }
}


// 影像緩衝區（8x8 模式為 64 像素灰階；16x16 模式為 packed 2-bit 64 位元組）
static uint8_t img[IMG_PIXELS];
static int32_t scores[10];

// Compute margin between highest and second-highest digit score
static int32_t Score_Gap(uint8_t best)
{
    uint8_t i, second = (best == 0) ? 1 : 0;
    for(i = 0; i < 10; i++)
        if(i != best && scores[i] > scores[second]) second = i;
    return scores[best] - scores[second];
}

#if USE_CNN_16X16
static void Print_Image_16x16(void)
{
    static const char shades[5] = " .:*";
    uint8_t gy, gx;
    printf("IMAGE 16x16\r\n");
    for(gy = 0u; gy < 16u; gy++)
    {
        for(gx = 0u; gx < 16u; gx++)
        {
            uint8_t v = (img[(uint8_t)((gy << 2) | (gx >> 2))] >> ((gx & 3u) << 1)) & 3u;
            putch(shades[v]);
            putch(' ');
        }
        printf("\r\n");
    }
}
#else
static void Print_Image(void)
{
    uint8_t i;
    printf("IMAGE 8x8\r\n");
    for(i=0;i<64;i++)
    {
        printf("%2u ", (unsigned int)img[i]);
        if((i & 7u)==7u) printf("\r\n");
    }
}

// Rotate 180
static void Rotate_Image(void)
{
    uint8_t i, temp;
    for(i = 0; i < 32; i++)
    {
        temp = img[i];
        img[i] = img[63 - i];
        img[63 - i] = temp;
    }
}

static int32_t fused_scores[10];

// Multi-scale margins over 32: 4/32 (1/8), 3/32, 2/32 (1/16).
// Ordered so 2/32 (most frequent best_mode) runs last to skip final image rebuild.
static const uint8_t MARGIN_NUM32[3] = { 4u, 3u, 2u };
#endif


#if DATASET_EXPORT
// Send one byte as two hex characters without allocating an extra buffer
static void Dataset_Hex(uint8_t value)
{
    static const char hex[] = "0123456789ABCDEF";
    putch(hex[value >> 4]);
    putch(hex[value & 0x0Fu]);
}

// Raw 64x64 bitmap: top-to-bottom, left-to-right, bit0 = leftmost pixel
static void Dataset_Bitmap(void)
{
    const uint8_t *raw = Ink_Raw();
    uint16_t i;
    printf("BITMAP ");
    for(i = 0; i < INK_BYTES; i++)
        Dataset_Hex(raw[i]);
    printf("\r\n");
}

// Re-run after timing completes so UART does not affect timing
static void Dataset_Send(const Img_BBox *bbox, uint8_t best_mode, uint8_t best_digit)
{
    uint8_t i;
    int32_t gap;
    printf("DATASET_BEGIN 2\r\n");
    Dataset_Bitmap();
#if USE_CNN_16X16
    Img_Resample16x16_2bit(img, bbox, 4u, 1u);
    (void)CNN_Scores(img, bbox, scores);
    gap = Score_Gap(best_digit);
    printf("MODE 4 %u %ld\r\n", (unsigned int)best_digit, (long)gap);
    printf("IMAGE ");
    for(i = 0; i < IMG_PIXELS; i++) Dataset_Hex(img[i]);
    printf("\r\nSCORES");
    for(i = 0; i < 10; i++) printf(" %ld", (long)scores[i]);
    printf("\r\n");
#else
    for(uint8_t mode = 0; mode < 3; mode++)
    {
        uint8_t digit;
        Img_ResampleExactBBox(img, bbox, MARGIN_NUM32[mode]);
        Img_SmoothGain5Tap(img);
        Rotate_Image();
        digit = MLP_Scores(img, scores);
        gap = Score_Gap(digit);
        printf("MODE %u %u %ld\r\n", (unsigned int)MARGIN_NUM32[mode],
               (unsigned int)digit, (long)gap);
        printf("IMAGE ");
        for(i = 0; i < IMG_PIXELS; i++) Dataset_Hex(img[i]);
        printf("\r\nSCORES");
        for(i = 0; i < 10; i++) printf(" %ld", (long)scores[i]);
        printf("\r\n");
    }
#endif
    printf("RESULT %u %u\r\n", (unsigned int)best_mode,
           (unsigned int)best_digit);
    printf("DATASET_END\r\n");
}
#endif

void Predict_Task(void)
{
    Img_BBox bbox;
    uint8_t best_mode = 0, best_digit = 0;
    uint32_t elapsed_ms;

    pen_down = 0;

    Predict_Timer_Start();

    if(!Img_FindBBox(&bbox))
    {
        (void)Predict_Timer_Stop();
        printf("Canvas Empty\r\n");
        return;
    }

#if USE_CNN_16X16
    Img_Resample16x16_2bit(img, &bbox, 4u, 1u);
    best_digit = CNN_Scores(img, &bbox, scores);

    elapsed_ms = Predict_Timer_Stop();

    SevenSeg_Show(best_digit);
    recognition_complete = 1;
    Print_Image_16x16();
#else
    {
        uint8_t mode, digit = 0, c;
        uint8_t side, prev_side = 0, best_side = 0;
        int32_t gap = 0, best_gap = 0, w;

        for(c = 0; c < 10; c++) fused_scores[c] = 0;

        for(mode = 0; mode < 3; mode++)
        {
            side = Img_CalcSide(&bbox, MARGIN_NUM32[mode]);
            if(mode == 0u || side != prev_side)
            {
                Img_ResampleExactBBox(img, &bbox, MARGIN_NUM32[mode]);
                Img_SmoothGain5Tap(img);
                Rotate_Image();
                digit = MLP_Scores(img, scores);
                gap = Score_Gap(digit);
                prev_side = side;
            }

            if(mode == 0u || gap > best_gap)
            {
                best_gap = gap;
                best_mode = mode;
                best_side = side;
            }

            // Clamp weight to [1, 255] so 3 * score * w cannot overflow int32_t
            w = gap >> 6;
            if(w < 1) w = 1;
            if(w > 255) w = 255;
            for(c = 0; c < 10; c++)
                fused_scores[c] += scores[c] * w;
        }

        for(c = 1; c < 10; c++)
        {
            if(fused_scores[c] > fused_scores[best_digit])
                best_digit = c;
        }

        // Rebuild representative best_mode image only if img[] does not already hold best_side
        if(best_side != prev_side)
        {
            Img_ResampleExactBBox(img, &bbox, MARGIN_NUM32[best_mode]);
            Img_SmoothGain5Tap(img);
            Rotate_Image();
        }
    }

    elapsed_ms = Predict_Timer_Stop();

    SevenSeg_Show(best_digit);
    recognition_complete = 1;
    Print_Image();
#endif
    printf("Prediction = %u\r\n", (unsigned int)best_digit);
    printf("Recognition Time = %lu ms\r\n", (unsigned long)elapsed_ms);
#if DATASET_EXPORT
    Dataset_Send(&bbox, best_mode, best_digit);
#endif
}

// Main

void main(void)
{
    // Clock = 8 MHz
    OSCCON = 0x72;

    // Digital I/O
    ADCON1 = 0x0F;
    CMCON = 0x07;

    // 先停用 SPI、CCP 與 PSP 模組
    SSPCON1 = 0x00;
    CCP1CON = 0x00;
    CCP2CON = 0x00;

    TRISEbits.PSPMODE = 0;

    LCD_CS = 1;
    TOUCH_CS = 1;

    TRISDbits.TRISD0 = 0;
    TRISDbits.TRISD3 = 0;

    // 初始化周邊模組
    SevenSeg_Init();
    Button_Init();
    UART_Init();
    SPI_Init();
    Timer2_Init();

    __delay_ms(500);

    Terminal_Clear();
    Terminal_Banner();
    printf("Initializing...\r\n");

    if(UART_DEBUG)
    {
        printf("\r\nLCD Drawing Test V4.3\r\n");

#if USE_HARDWARE_SPI

        printf("LCD: Hardware SPI\r\n");
        printf("Touch: Hardware SPI\r\n");

#else

        printf("LCD: Software SPI\r\n");
        printf("Touch: Software SPI\r\n");

#endif

        printf("Initializing LCD...\r\n");
    }

    LCD_Init();
    Touch_Init();

    // 執行一次 Touch ADC 讀取以初始化 PENIRQ 狀態
    Touch_ReadADC(0x90);

    if(UART_DEBUG)
        printf("Initializing Canvas...\r\n");

    LCD_Clear();
    Ink_Clear();
    printf("System Ready\r\n");

    if(UART_DEBUG)
    {
        printf("Touch to Draw\r\n");
        printf("Black Button to Clear\r\n");
    }

    Button_Enable();

    while(1)
    {
        uint8_t events;

#if DATASET_EXPORT && DATASET_AUTO_CLEAR
        Dataset_Command_Task();
#endif
        // 原子讀取及清除事件，避免主程式與 ISR 同時修改旗標。
        INTCONbits.GIE = 0;
        events = button_events;
        button_events = 0;
        if(events) action_busy = 1;
        INTCONbits.GIE = 1;

        // 清除優先；LCD、UART 和 MLP 只在 Main Loop 執行。
        if(events & EVENT_CLEAR)
        {
            Canvas_Clear();
        }
        else if(events & EVENT_PREDICT)
        {
            if(clear_state == BTN_IDLE && BTN_CLEAR != 0)
                Predict_Task();
        }
        action_busy = 0;

        // 辨識後保留 LCD 筆跡，按黑色按鈕開始下一筆
        if(!recognition_complete && clear_state == BTN_IDLE &&
           predict_state == BTN_IDLE && BTN_CLEAR != 0 && BTN_PREDICT != 0)
            Touch_Task();
    }
}

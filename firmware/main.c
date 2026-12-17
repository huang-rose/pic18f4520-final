#include <xc.h>
#include <stdint.h>
#include <stdio.h>
#include "ink_map.h"
#include "img_prep.h"
#include "mlp_run.h"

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

#define SPI_MODE 0x21 // 8 MHz / 16 = 500 kHz

// UART Debug
#define UART_DEBUG 0

// 1 = 輸出資料集封包，0 = 原本展示模式
#define DATASET_EXPORT 1

// 1 = UART 自動清除，0 = 僅使用黑色按鈕清除
#define DATASET_AUTO_CLEAR 0

// LCD 解析度
#define LCD_WIDTH 240
#define LCD_HEIGHT 320

// RGB565
#define BLACK 0x0000
#define WHITE 0xFFFF

// LCD 控制腳位
#define LCD_CS LATDbits.LATD0
#define LCD_RST LATDbits.LATD1
#define LCD_DC LATDbits.LATD2

// Touch 控制腳位
#define TOUCH_CS LATDbits.LATD3
#define TOUCH_IRQ PORTBbits.RB0

// SPI 腳位
#define SPI_SCK LATCbits.LATC3
#define SPI_MOSI LATCbits.LATC5
#define SPI_MISO PORTCbits.RC4

// 實體按鈕腳位（低電位觸發）
#define BTN_CLEAR PORTBbits.RB1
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
static uint32_t last_clear_us = 0;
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
    if (clear_state != BTN_IDLE)
    {
        if (BTN_CLEAR == 0)
        {
            clear_high_count = 0;
            if (clear_state == BTN_PRESS && ++clear_count >= BUTTON_DEBOUNCE_MS)
            {
                button_events |= EVENT_CLEAR;
                clear_state = BTN_RELEASE;
            }
        }
        else
        {
            clear_count = 0;
            if (++clear_high_count >= BUTTON_DEBOUNCE_MS)
            {
                clear_state = BTN_IDLE;
                INTCON3bits.INT1IF = 0;
                INTCON3bits.INT1IE = 1;
                // 避免重新啟用中斷時漏掉剛發生的按下
                if (BTN_CLEAR == 0)
                {
                    INTCON3bits.INT1IE = 0;
                    clear_state = BTN_PRESS;
                    clear_count = 0;
                    clear_high_count = 0;
                }
            }
        }
    }

    if (predict_state != BTN_IDLE)
    {
        if (BTN_PREDICT == 0)
        {
            predict_high_count = 0;
            if (predict_state == BTN_PRESS && ++predict_count >= BUTTON_DEBOUNCE_MS)
            {
                // 運算或清除期間不排入重複辨識事件
                if (!action_busy && clear_state == BTN_IDLE && !(button_events & EVENT_CLEAR))
                    button_events |= EVENT_PREDICT;
                predict_state = BTN_RELEASE;
            }
        }
        else
        {
            predict_count = 0;
            if (++predict_high_count >= BUTTON_DEBOUNCE_MS)
            {
                predict_state = BTN_IDLE;
                INTCON3bits.INT2IF = 0;
                INTCON3bits.INT2IE = 1;
                if (BTN_PREDICT == 0)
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
    if (INTCON3bits.INT1IE && INTCON3bits.INT1IF)
    {
        INTCON3bits.INT1IE = 0;
        INTCON3bits.INT1IF = 0;
        clear_state = BTN_PRESS;
        clear_count = 0;
        clear_high_count = 0;
    }

    // INT2：紅色按鈕，下降沿觸發
    if (INTCON3bits.INT2IE && INTCON3bits.INT2IF)
    {
        INTCON3bits.INT2IE = 0;
        INTCON3bits.INT2IF = 0;
        // 忙碌時忽略此次按下，直到按鈕穩定放開
        predict_state = action_busy ? BTN_RELEASE : BTN_PRESS;
        predict_count = 0;
        predict_high_count = 0;
    }

    if (PIE1bits.TMR2IE && PIR1bits.TMR2IF)
    {
        PIR1bits.TMR2IF = 0;
        system_ticks_ms++;
        Button_Tick();
    }
}

// 高解析度時間戳記：結合 1 ms 時基與 TMR2 (8 us / tick @ 8 MHz Fosc, 1:16 Prescaler)
typedef struct
{
    uint32_t ms;
    uint8_t tmr;
} Timer_Stamp;

// 8-bit MCU 讀取 32-bit 計數值與 TMR2 時暫停中斷，確保 ms 與 TMR2 原子一致。
static void Timer_StampNow(Timer_Stamp *st)
{
    uint8_t gie = INTCONbits.GIE;
    uint32_t ms;
    uint8_t tmr;

    INTCONbits.GIE = 0;
    ms = system_ticks_ms;
    tmr = TMR2;
    if (PIR1bits.TMR2IF)
    {
        tmr = TMR2;
        ms++;
    }
    INTCONbits.GIE = gie;

    st->ms = ms;
    st->tmr = tmr;
}

static uint32_t Timer_ElapsedUs(const Timer_Stamp *start, const Timer_Stamp *end)
{
    uint32_t dms = end->ms - start->ms;
    int16_t dt = (int16_t)end->tmr - (int16_t)start->tmr;
    if (dt < 0)
    {
        if (dms > 0UL)
        {
            dms--;
            dt += 125;
        }
        else
        {
            dt = 0;
        }
    }
    return dms * 1000UL + (uint32_t)((uint16_t)dt << 3);
}

static void Print_TimeMs(const char *label, uint32_t us)
{
    uint32_t ms_int = us / 1000UL;
    uint16_t ms_frac = (uint16_t)(us % 1000UL);
    printf("%s%lu.%03u ms\r\n", label, (unsigned long)ms_int, (unsigned int)ms_frac);
}

// UART 初始化

void UART_Init(void)
{
    TRISCbits.TRISC6 = 1;
    TRISCbits.TRISC7 = 1;

    TXSTA = 0x24;
    RCSTA = 0x90;
    BAUDCON = 0x00;

    SPBRG = 51; // 8 MHz, BRGH=1, 9600 bps
}

void putch(char data)
{
    while (!PIR1bits.TXIF)
        ;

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
    printf(" Model : INT8 MLP\r\n");
    printf(" Input : 8x8 Grayscale\r\n\r\n");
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

    if (SSPSTATbits.BF)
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

    while (!SSPSTATbits.BF)
        ;

    received = SSPBUF;

    PIR1bits.SSPIF = 0;

    return received;

#else

    uint8_t i;
    uint8_t received = 0;

    for (i = 0; i < 8; i++)
    {
        SPI_SCK = 0;

        SPI_MOSI = (data & 0x80) ? 1 : 0;

        __delay_us(2);

        SPI_SCK = 1;

        __delay_us(2);

        received <<= 1;

        if (SPI_MISO)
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
    for (i = 0; i < 8; i++)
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
    if (x >= LCD_WIDTH || y >= LCD_HEIGHT)
        return;

    if (x < 0)
    {
        w += x;
        x = 0;
    }

    if (y < 0)
    {
        h += y;
        y = 0;
    }

    if (x + w > LCD_WIDTH)
        w = LCD_WIDTH - x;

    if (y + h > LCD_HEIGHT)
        h = LCD_HEIGHT - y;

    if (w <= 0 || h <= 0)
        return;

    high_byte = (uint8_t)(color >> 8);
    low_byte = (uint8_t)color;

    TOUCH_CS = 1;

    LCD_SetWindow(x, y,
                  x + w - 1,
                  y + h - 1);

    LCD_DC = 1;
    LCD_CS = 0;

    for (row = 0; row < h; row++)
    {
        for (col = 0; col < w; col++)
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

    for (row = 0; row < LCD_HEIGHT; row++)
    {
        for (col = 0; col < LCD_WIDTH * 2; col++)
        {
            SSPBUF = 0xFF;

            while (!SSPSTATbits.BF)
                ;

            (void)SSPBUF;
        }
    }

#else

    // MOSI 固定為 1，連續送出白色像素
    SPI_MOSI = 1;
    SPI_SCK = 0;

    for (row = 0; row < LCD_HEIGHT; row++)
    {
        for (col = 0; col < LCD_WIDTH * 16; col++)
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

    if (!canvas_dirty)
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

    if (!canvas_dirty)
    {
        dirty_x_min = x0;
        dirty_x_max = x1;

        dirty_y_min = y0;
        dirty_y_max = y1;

        canvas_dirty = 1;
    }

    else
    {
        if (x0 < dirty_x_min)
            dirty_x_min = x0;

        if (x1 > dirty_x_max)
            dirty_x_max = x1;

        if (y0 < dirty_y_min)
            dirty_y_min = y0;

        if (y1 > dirty_y_max)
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

    if (dx < 0)
        dx = -dx;

    dy = y1 - y0;

    if (dy < 0)
        dy = -dy;

    dy = -dy;

    sx = (x0 < x1) ? 1 : -1;
    sy = (y0 < y1) ? 1 : -1;

    err = dx + dy;

    while (1)
    {
        // 每 3 步繪製一次筆刷點
        if (step == 0)
            LCD_DrawPoint(x0, y0);

        if (x0 == x1 && y0 == y1)
        {
            if (step != 0)
                LCD_DrawPoint(x0, y0);

            break;
        }

        e2 = 2 * err;

        if (e2 >= dy)
        {
            err += dy;
            x0 += sx;
        }

        if (e2 <= dx)
        {
            err += dx;
            y0 += sy;
        }

        step++;

        if (step >= 3)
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

    value = ((uint16_t)high_byte << 8) | low_byte;

    // 取出 12-bit ADC 數值
    return (value >> 3) & 0x0FFF;
}

// Median Filter

uint16_t Median3(uint16_t a,
                 uint16_t b,
                 uint16_t c)
{
    uint16_t temp;

    if (a > b)
    {
        temp = a;
        a = b;
        b = temp;
    }

    if (b > c)
    {
        temp = b;
        b = c;
        c = temp;
    }

    if (a > b)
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
    if (value < min_value)
        return min_value;

    if (value > max_value)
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
    x = ((int32_t)raw_y - TOUCH_Y_MIN) * (LCD_WIDTH - 1) / (TOUCH_Y_MAX - TOUCH_Y_MIN);

    // Raw X -> LCD Y
    y = ((int32_t)raw_x - TOUCH_X_MIN) * (LCD_HEIGHT - 1) / (TOUCH_X_MAX - TOUCH_X_MIN);

    if (REVERSE_LCD_X)
        x = (LCD_WIDTH - 1) - x;

    if (REVERSE_LCD_Y)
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

    if (TOUCH_IRQ != 0)
        return 0;

    raw_x = Touch_ReadMedian(0xD0);
    raw_y = Touch_ReadMedian(0x90);

    __delay_us(100);

    if (TOUCH_IRQ != 0)
        return 0;

    // 排除 ADC 極限值
    if (raw_x == 0 || raw_x == 4095 ||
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
        0x12, 0x02, 0x78, 0x00, 0x10};
    uint8_t pattern;

    if (digit > 9)
        return;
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
    Timer_Stamp t0, t1;

    pen_down = 0;
    SevenSeg_Clear();
    Terminal_Clear();
    Terminal_Banner();
    printf("Clearing...\r\n");
    Ink_Clear();
    Timer_StampNow(&t0);
    LCD_ClearDirty();
    Timer_StampNow(&t1);
    last_clear_us = Timer_ElapsedUs(&t0, &t1);
    recognition_complete = 0;
    Print_TimeMs("Clear Time     = ", last_clear_us);
    printf("Ready\r\n");
}

#if DATASET_EXPORT && DATASET_AUTO_CLEAR
// UART Polling：接收 Python 傳送的 C，清除完成後回覆 CLEAR_OK
static void Dataset_Command_Task(void)
{
    uint8_t command;
    if (RCSTAbits.OERR)
    {
        RCSTAbits.CREN = 0;
        RCSTAbits.CREN = 1;
    }
    while (PIR1bits.RCIF)
    {
        if (RCSTAbits.FERR)
        {
            command = RCREG;
            continue;
        }
        command = RCREG;
        if (command == 'C')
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

    if (Touch_GetPoint(&x, &y))
    {
        // 首次觸碰時繪製起點
        if (!pen_down)
        {
            pen_down = 1;

            LCD_DrawPoint(x, y);

            if (UART_DEBUG)
                printf("Touch Down\r\n");

            debug_count = 0;
        }

        else if (x != last_x || y != last_y)
        {
            LCD_DrawLine(last_x, last_y, x, y);
        }

        last_x = x;
        last_y = y;

        if (UART_DEBUG)
        {
            if (debug_count == 0)
            {
                printf("LCD X=%u, Y=%u\r\n",
                       (unsigned int)x,
                       (unsigned int)y);
            }

            debug_count++;

            if (debug_count >= 8)
                debug_count = 0;
        }
    }

    else
    {
        if (pen_down)
        {
            pen_down = 0;

            if (UART_DEBUG)
                printf("Touch Up\r\n");
        }
    }
}

// 8x8 灰階影像緩衝區
static uint8_t img[IMG_PIXELS];

static void Print_Image(void)
{
    uint8_t i;
    printf("IMAGE 8x8\r\n");
    for (i = 0; i < 64; i++)
    {
        printf("%2u ", (unsigned int)img[i]);
        if ((i & 7u) == 7u)
            printf("\r\n");
    }
}

// Rotate 180
static void Rotate_Image(void)
{
    uint8_t i, temp;
    for (i = 0; i < 32; i++)
    {
        temp = img[i];
        img[i] = img[63 - i];
        img[63 - i] = temp;
    }
}

static int32_t scores[10];

// 計算最高與次高 Score 的差值
static int32_t Score_Gap(uint8_t best)
{
    uint8_t i, second = (best == 0) ? 1 : 0;
    for (i = 0; i < 10; i++)
        if (i != best && scores[i] > scores[second])
            second = i;
    return scores[best] - scores[second];
}

#if DATASET_EXPORT
// 以兩個十六進位字元傳送一個 Byte，不額外配置 Bitmap 緩衝區
static void Dataset_Hex(uint8_t value)
{
    static const char hex[] = "0123456789ABCDEF";
    putch(hex[value >> 4]);
    putch(hex[value & 0x0Fu]);
}

// 原始 Bitmap：由上到下、由左到右，每 Byte 的 bit0 為最左像素
static void Dataset_Bitmap(void)
{
    uint8_t x, y, b, k;
    printf("BITMAP ");
    for (y = 0; y < INK_SIZE; y++)
    {
        for (x = 0; x < INK_SIZE; x += 8)
        {
            b = 0;
            for (k = 0; k < 8; k++)
                b |= (uint8_t)(Ink_Get(x + k, y) << k);
            Dataset_Hex(b);
        }
    }
    printf("\r\n");
}

// 在原本計時及辨識結束後重新取得三種模式，避免 UART 影響計時
static void Dataset_Send(uint8_t best_mode, uint8_t best_digit)
{
    uint8_t mode, divisor, digit, i;
    int32_t gap;
    printf("DATASET_BEGIN 1\r\n");
    Dataset_Bitmap();
    for (mode = 0; mode < 3; mode++)
    {
        divisor = (mode == 0) ? 8 : ((mode == 1) ? 16 : 0);
        if (!Img_PrepareMargin(img, divisor))
            return;
        Rotate_Image();
        digit = MLP_Scores(img, scores);
        gap = Score_Gap(digit);
        printf("MODE %u %u %ld\r\n", (unsigned int)divisor,
               (unsigned int)digit, (long)gap);
        printf("IMAGE ");
        for (i = 0; i < IMG_PIXELS; i++)
            Dataset_Hex(img[i]);
        printf("\r\nSCORES");
        for (i = 0; i < 10; i++)
            printf(" %ld", (long)scores[i]);
        printf("\r\n");
    }
    printf("RESULT %u %u\r\n", (unsigned int)best_mode,
           (unsigned int)best_digit);
    printf("DATASET_END\r\n");
}
#endif

void Predict_Task(void)
{
    uint8_t mode, divisor, digit, best_mode = 0, best_digit = 0;
    int32_t gap, best_gap = 0;
    Timer_Stamp t_total_start, t_total_end, t0, t1;
    uint32_t prep_us = 0UL;
    uint32_t infer_us = 0UL;
    uint32_t total_us = 0UL;

    pen_down = 0;

    // 比較三種 Margin，選擇 Gap 最大的辨識結果
    Timer_StampNow(&t_total_start);

    for (mode = 0; mode < 3; mode++)
    {
        divisor = (mode == 0) ? 8 : ((mode == 1) ? 16 : 0);
        Timer_StampNow(&t0);
        if (!Img_PrepareMargin(img, divisor))
        {
            printf("Canvas Empty\r\n");
            return;
        }
        Rotate_Image();
        Timer_StampNow(&t1);
        prep_us += Timer_ElapsedUs(&t0, &t1);

        Timer_StampNow(&t0);
        digit = MLP_Scores(img, scores);
        gap = Score_Gap(digit);
        Timer_StampNow(&t1);
        infer_us += Timer_ElapsedUs(&t0, &t1);

        if (mode == 0 || gap > best_gap)
        {
            best_gap = gap;
            best_mode = mode;
            best_digit = digit;
        }
    }

    // 重新產生最佳 Margin 的影像至 Buffer
    divisor = (best_mode == 0) ? 8 : ((best_mode == 1) ? 16 : 0);
    Timer_StampNow(&t0);
    if (!Img_PrepareMargin(img, divisor))
    {
        return;
    }
    Rotate_Image();
    Timer_StampNow(&t1);
    prep_us += Timer_ElapsedUs(&t0, &t1);

    Timer_StampNow(&t_total_end);
    total_us = Timer_ElapsedUs(&t_total_start, &t_total_end);

    SevenSeg_Show(best_digit);
    recognition_complete = 1;
    Print_Image();
    printf("Prediction     = %u\r\n", (unsigned int)best_digit);
    Print_TimeMs("Prep Time      = ", prep_us);
    Print_TimeMs("Inference Time = ", infer_us);
    Print_TimeMs("Total Time     = ", total_us);
    Print_TimeMs("Clear Time     = ", last_clear_us);
#if DATASET_EXPORT
    Dataset_Send(best_mode, best_digit);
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

    if (UART_DEBUG)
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

    if (UART_DEBUG)
        printf("Initializing Canvas...\r\n");

    LCD_Clear();
    Ink_Clear();
    printf("System Ready\r\n");

    if (UART_DEBUG)
    {
        printf("Touch to Draw\r\n");
        printf("Black Button to Clear\r\n");
    }

    Button_Enable();

    while (1)
    {
        uint8_t events;

#if DATASET_EXPORT && DATASET_AUTO_CLEAR
        Dataset_Command_Task();
#endif
        // 原子讀取及清除事件，避免主程式與 ISR 同時修改旗標。
        INTCONbits.GIE = 0;
        events = button_events;
        button_events = 0;
        if (events)
            action_busy = 1;
        INTCONbits.GIE = 1;

        // 清除優先；LCD、UART 和 MLP 只在 Main Loop 執行。
        if (events & EVENT_CLEAR)
        {
            Canvas_Clear();
        }
        else if (events & EVENT_PREDICT)
        {
            if (clear_state == BTN_IDLE && BTN_CLEAR != 0)
                Predict_Task();
        }
        action_busy = 0;

        // 辨識後保留 LCD 筆跡，按黑色按鈕開始下一筆
        if (!recognition_complete && clear_state == BTN_IDLE &&
            predict_state == BTN_IDLE && BTN_CLEAR != 0 && BTN_PREDICT != 0)
            Touch_Task();
    }
}

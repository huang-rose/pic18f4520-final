// PIC18F4520 Standalone Handwritten Math Expression Calculator (calc_main.c)
//   Input (UART 115200): Raw XPT2046/ILI9341 strokes (0..255 x 0..140, 1:1 aspect), zero PC AI!
//   On-Chip Pipeline:
//     1. Multi-Stroke Grouping & Left-to-Right Character Segmentation (up to 20 strokes / 16 chars / 180 pts)
//     2. 16x16 2-bit -> 2-Layer LeNet-Tiny INT8 CNN (Conv1 3x3 1->8 + MaxPool -> Conv2 3x3 8->24 + MaxPool = 216) + 4 Topo = 220 -> 18 symbols + Incremental Per-Char Cache
//     3. Iterative Shunting-Yard Math Parser (multi-digit, decimals, + - * /, nested (), unary -, div0 guard, 0 recursion)
//     4. 1.3" I2C OLED (RC3/RC4, 0x78, SH1106) live expression + large answer display
#pragma config OSC = INTIO67, FCMEN = OFF, IESO = OFF
#pragma config PWRT = ON, BOREN = OFF, WDT = OFF
#pragma config MCLRE = ON, LPT1OSC = OFF, PBADEN = OFF
#pragma config STVREN = ON, LVP = OFF, XINST = OFF

#include <xc.h>
#include <stdint.h>
#include "calc_model.h"

#define _XTAL_FREQ      32000000UL
#define OLED_ADDR       0x78
#ifndef OLED_COL_OFFSET
#define OLED_COL_OFFSET 2   // 2 for 1.3" SH1106; 0 for SSD1306
#endif

#define CMD_PING        0xA0
#define CMD_PROFILE     0xA5
#define CMD_EVAL        0xC1
#define CMD_CLEAR       0xC3

#ifdef __XC8
typedef __int24 fast_acc_t;
#else
typedef int32_t fast_acc_t;
#endif

#define MAX_STROKES     20
#define MAX_PTS         180
#define MAX_CHARS       16

// ---- Bank-packed RAM buffers (~990 B total out of 1,536 B) ----
static uint8_t pt_x[MAX_PTS];
static uint8_t pt_y[MAX_PTS];
static uint8_t st_off[MAX_STROKES + 1];
static uint8_t st_x0[MAX_STROKES], st_x1[MAX_STROKES], st_y0[MAX_STROKES], st_y1[MAX_STROKES];
static uint8_t st_grp[MAX_STROKES];
static uint8_t grp_order[MAX_CHARS];
static uint8_t grp_x0[MAX_CHARS], grp_y0[MAX_CHARS], grp_x1[MAX_CHARS], grp_y1[MAX_CHARS];
static uint8_t n_strokes, n_chars;
static uint8_t line_y0, line_h;

static uint8_t  bmp2b_0[32];   // 16x16 2-bit packed rows 0..7 (fits in 60B bank tail!)
static uint8_t  bmp2b_1[32];   // 16x16 2-bit packed rows 8..15 (fits in 60B bank tail!)
static uint8_t  p1_a[196];     // Pool1 7x7 ch 0..3 (bank-packed < 256B)
static uint8_t  p1_b[196];     // Pool1 7x7 ch 4..7 (bank-packed < 256B)
static uint8_t  p1_nz[7];      // 7x7 nonzero cell bitmask (7B -> skips empty cells in Conv2!)
static int32_t  logits[CALC_OUT_DIM];
static char     expr_buf[MAX_CHARS + 2];

// Incremental per-character cache (48B -> only re-runs CNN on newly modified character!)
static uint16_t cache_sig[MAX_CHARS];
static char     cache_ch[MAX_CHARS];
static uint8_t  cache_lh;
static uint16_t last_eval_ticks;
static uint8_t  last_cnn_runs;

// ---- UART (115200 bps @ 32 MHz, BRG16=1 BRGH=1 SPBRG=68 -> +0.64%) ----
static void uart_init(void) {
    TRISCbits.TRISC6 = 0;
    TRISCbits.TRISC7 = 1;
    TXSTA = 0x24;
    RCSTA = 0x90;
    BAUDCON = 0x08;
    SPBRGH = 0;
    SPBRG = 68;
}

static void uart_tx(uint8_t b) {
    while (!PIR1bits.TXIF);
    TXREG = b;
}

static uint8_t uart_rx(void) {
    if (RCSTAbits.OERR) {
        RCSTAbits.CREN = 0;
        RCSTAbits.CREN = 1;
    }
    while (!PIR1bits.RCIF);
    return RCREG;
}

// ---- Minimal 1.3" I2C OLED Driver (zero framebuffer, timeout-protected) ----
#ifndef __XC8
static inline void oled_init(void) {}
static inline void oled_show_boot(void) {}
static inline void oled_show_result(const char *expr, uint8_t status, int32_t val_x100) {
    (void)expr; (void)status; (void)val_x100;
}
#else
static void i2c_init(void) {
    TRISCbits.TRISC3 = 1;
    TRISCbits.TRISC4 = 1;
    SSPSTAT = 0x00;
    SSPCON1 = 0x28;
    SSPCON2 = 0x00;
    SSPADD  = 19;
}

static void i2c_wait(void) {
    uint16_t t = 2000;
    while (((SSPSTAT & 0x04) || (SSPCON2 & 0x1F)) && --t);
}

static void i2c_start(void) {
    i2c_wait();
    SSPCON2bits.SEN = 1;
    uint16_t t = 2000;
    while (SSPCON2bits.SEN && --t);
}

static void i2c_stop(void) {
    i2c_wait();
    SSPCON2bits.PEN = 1;
    uint16_t t = 2000;
    while (SSPCON2bits.PEN && --t);
}

static void i2c_write(uint8_t b) {
    i2c_wait();
    SSPBUF = b;
    uint16_t t = 2000;
    while (SSPSTATbits.BF && --t);
    i2c_wait();
}

static void oled_cmd(uint8_t c) {
    i2c_start();
    i2c_write(OLED_ADDR);
    i2c_write(0x00);
    i2c_write(c);
    i2c_stop();
}

static void oled_set_pos(uint8_t page, uint8_t col) {
    col = (uint8_t)(col + OLED_COL_OFFSET);
    i2c_start();
    i2c_write(OLED_ADDR);
    i2c_write(0x00);
    i2c_write((uint8_t)(0xB0 | (page & 7)));
    i2c_write((uint8_t)(0x00 | (col & 0x0F)));
    i2c_write((uint8_t)(0x10 | (col >> 4)));
    i2c_stop();
}

static void oled_clear(void) {
    for (uint8_t p = 0; p < 8; p++) {
        oled_set_pos(p, 0);
        i2c_start();
        i2c_write(OLED_ADDR);
        i2c_write(0x40);
        for (uint8_t x = 0; x < 128; x++) i2c_write(0x00);
        i2c_stop();
    }
}

static void oled_init(void) {
    i2c_init();
    __delay_ms(40);
    static const uint8_t seq[] = {
        0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40,
        0x8D, 0x14, 0xA1, 0xC8, 0xDA, 0x12, 0x81, 0xCF,
        0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF
    };
    for (uint8_t i = 0; i < sizeof(seq); i++) oled_cmd(seq[i]);
    oled_clear();
}

// Compact 5x7 font for '0'-'9', '+', '-', '*', '/', '(', ')', '.', '=', ' ', 'E', 'R', 'C', 'A', 'L', 'D', 'I', 'V', 'P'
static const uint8_t *font_glyph(char ch) {
    static const uint8_t g_sp[5]  = {0x00,0x00,0x00,0x00,0x00};
    static const uint8_t g_dig[10][5] = {
        {0x3E,0x51,0x49,0x45,0x3E}, {0x00,0x42,0x7F,0x40,0x00},
        {0x42,0x61,0x51,0x49,0x46}, {0x21,0x41,0x45,0x4B,0x31},
        {0x18,0x14,0x12,0x7F,0x10}, {0x27,0x45,0x45,0x45,0x39},
        {0x3C,0x4A,0x49,0x49,0x30}, {0x01,0x71,0x09,0x05,0x03},
        {0x36,0x49,0x49,0x49,0x36}, {0x06,0x49,0x49,0x29,0x1E}
    };
    static const uint8_t g_pl[5]  = {0x08,0x08,0x3E,0x08,0x08};
    static const uint8_t g_mi[5]  = {0x08,0x08,0x08,0x08,0x08};
    static const uint8_t g_mu[5]  = {0x14,0x08,0x3E,0x08,0x14};
    static const uint8_t g_di[5]  = {0x20,0x10,0x08,0x04,0x02};
    static const uint8_t g_lp[5]  = {0x00,0x1C,0x22,0x41,0x00};
    static const uint8_t g_rp[5]  = {0x00,0x41,0x22,0x1C,0x00};
    static const uint8_t g_dt[5]  = {0x00,0x60,0x60,0x00,0x00};
    static const uint8_t g_eq[5]  = {0x14,0x14,0x14,0x14,0x14};
    static const uint8_t g_E[5]   = {0x7F,0x49,0x49,0x49,0x41};
    static const uint8_t g_R[5]   = {0x7F,0x09,0x19,0x29,0x46};
    static const uint8_t g_C[5]   = {0x3E,0x41,0x41,0x41,0x22};
    static const uint8_t g_A[5]   = {0x7E,0x11,0x11,0x11,0x7E};
    static const uint8_t g_L[5]   = {0x7F,0x40,0x40,0x40,0x40};
    static const uint8_t g_D[5]   = {0x7F,0x41,0x41,0x22,0x1C};
    static const uint8_t g_I[5]   = {0x00,0x41,0x7F,0x41,0x00};
    static const uint8_t g_V[5]   = {0x1F,0x20,0x40,0x20,0x1F};
    static const uint8_t g_P[5]   = {0x7F,0x09,0x09,0x09,0x06};
    if (ch >= '0' && ch <= '9') return g_dig[ch - '0'];
    switch (ch) {
        case '+': return g_pl; case '-': return g_mi; case '*': return g_mu;
        case '/': return g_di; case '(': return g_lp; case ')': return g_rp;
        case '.': return g_dt; case '=': return g_eq; case 'E': return g_E;
        case 'R': return g_R;  case 'C': return g_C;  case 'A': return g_A;
        case 'L': return g_L;  case 'D': return g_D;  case 'I': return g_I;
        case 'V': return g_V;  case 'P': return g_P;  default:  return g_sp;
    }
}

static void oled_str(uint8_t page, uint8_t col, const char *s) {
    oled_set_pos(page, col);
    i2c_start();
    i2c_write(OLED_ADDR);
    i2c_write(0x40);
    while (*s && col <= 122) {
        const uint8_t *g = font_glyph(*s++);
        for (uint8_t i = 0; i < 5; i++) i2c_write(g[i]);
        i2c_write(0x00);
        col += 6;
    }
    i2c_stop();
}

static uint8_t stretch_lo(uint8_t b) {
    uint8_t r = 0;
    if (b & 1) r |= 0x03; if (b & 2) r |= 0x0C;
    if (b & 4) r |= 0x30; if (b & 8) r |= 0xC0;
    return r;
}

static uint8_t stretch_hi(uint8_t b) {
    uint8_t r = 0;
    if (b & 16) r |= 0x03; if (b & 32) r |= 0x0C;
    if (b & 64) r |= 0x30; if (b & 128) r |= 0xC0;
    return r;
}

static void oled_str2x(uint8_t page, uint8_t col, const char *s) {
    for (uint8_t half = 0; half < 2; half++) {
        uint8_t c = col;
        oled_set_pos((uint8_t)(page + half), c);
        i2c_start();
        i2c_write(OLED_ADDR);
        i2c_write(0x40);
        const char *p = s;
        while (*p && c <= 116) {
            const uint8_t *g = font_glyph(*p++);
            for (uint8_t i = 0; i < 5; i++) {
                uint8_t v = half ? stretch_hi(g[i]) : stretch_lo(g[i]);
                i2c_write(v); i2c_write(v);
            }
            i2c_write(0x00); i2c_write(0x00);
            c += 12;
        }
        i2c_stop();
    }
}

static void fmt_val_x100(int32_t v, char *buf) {
    uint8_t p = 0;
    buf[p++] = '=';
    buf[p++] = ' ';
    if (v < 0) { buf[p++] = '-'; v = -v; }
    uint32_t whole = (uint32_t)v / 100UL;
    uint8_t  frac  = (uint8_t)((uint32_t)v % 100UL);
    char tmp[12];
    uint8_t n = 0;
    if (whole == 0) tmp[n++] = '0';
    else while (whole) { tmp[n++] = (char)('0' + (whole % 10UL)); whole /= 10UL; }
    while (n--) buf[p++] = tmp[n];
    if (frac) {
        buf[p++] = '.';
        buf[p++] = (char)('0' + (frac / 10));
        if (frac % 10) buf[p++] = (char)('0' + (frac % 10));
    }
    buf[p] = '\0';
}

static void oled_show_boot(void) {
    oled_clear();
    oled_str2x(1, 10, "PIC18");
    oled_str2x(4, 10, "CALC");
}

static void oled_show_result(const char *expr, uint8_t status, int32_t val_x100) {
    oled_clear();
    oled_str(0, 0, "CALC");
    oled_str(2, 0, expr);
    if (status == 0) {
        char ans[18];
        fmt_val_x100(val_x100, ans);
        oled_str2x(5, 0, ans);
    } else if (status == 2) {
        oled_str2x(5, 0, "DIV 0");
    } else {
        oled_str2x(5, 0, "ERR");
    }
}
#endif

// ---- Step 1: Multi-Stroke Grouping & Left-to-Right Character Segmentation ----
static uint8_t strokes_overlap_x(uint8_t i, uint8_t j) {
    uint8_t a0 = st_x0[i], a1 = st_x1[i];
    uint8_t b0 = st_x0[j], b1 = st_x1[j];
    // Check if either stroke's X-center lies inside the other's [x0-2, x1+2]
    uint16_t ac = (uint16_t)a0 + a1;
    uint16_t bc = (uint16_t)b0 + b1;
    uint8_t a0p = (a0 > 2) ? (uint8_t)(a0 - 2) : 0;
    uint8_t a1p = (a1 < 253) ? (uint8_t)(a1 + 2) : 255;
    uint8_t b0p = (b0 > 2) ? (uint8_t)(b0 - 2) : 0;
    uint8_t b1p = (b1 < 253) ? (uint8_t)(b1 + 2) : 255;
    if (ac >= (uint16_t)b0p * 2 && ac <= (uint16_t)b1p * 2) return 1;
    if (bc >= (uint16_t)a0p * 2 && bc <= (uint16_t)a1p * 2) return 1;
    // Or X-interval overlap >= 35% of narrower stroke
    uint8_t lo = (a0 > b0) ? a0 : b0;
    uint8_t hi = (a1 < b1) ? a1 : b1;
    if (hi <= lo) return 0;
    uint8_t ov = (uint8_t)(hi - lo);
    uint8_t wa = (uint8_t)(a1 - a0), wb = (uint8_t)(b1 - b0);
    uint8_t mw = (wa < wb) ? wa : wb;
    return ((uint16_t)ov * 100U >= (uint16_t)mw * 35U) ? 1 : 0;
}

static void segment_strokes(void) {
    uint8_t ly0 = 255, ly1 = 0;
    for (uint8_t i = 0; i < n_strokes; i++) {
        uint8_t x0 = 255, y0 = 255, x1 = 0, y1 = 0;
        for (uint8_t k = st_off[i]; k < st_off[i + 1]; k++) {
            uint8_t x = pt_x[k], y = pt_y[k];
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (y < y0) y0 = y;
            if (y > y1) y1 = y;
        }
        st_x0[i] = x0; st_x1[i] = x1; st_y0[i] = y0; st_y1[i] = y1;
        st_grp[i] = i;
        if (y0 < ly0) ly0 = y0;
        if (y1 > ly1) ly1 = y1;
    }
    line_y0 = ly0;
    line_h = (ly1 > ly0 + 4) ? (uint8_t)(ly1 - ly0) : 24;

    // Transitive closure of X-overlapping strokes
    uint8_t changed = 1;
    while (changed) {
        changed = 0;
        for (uint8_t i = 0; i < n_strokes; i++) {
            for (uint8_t j = (uint8_t)(i + 1); j < n_strokes; j++) {
                if (st_grp[i] != st_grp[j] && strokes_overlap_x(i, j)) {
                    uint8_t keep = (st_grp[i] < st_grp[j]) ? st_grp[i] : st_grp[j];
                    uint8_t drop = (st_grp[i] < st_grp[j]) ? st_grp[j] : st_grp[i];
                    for (uint8_t k = 0; k < n_strokes; k++)
                        if (st_grp[k] == drop) st_grp[k] = keep;
                    changed = 1;
                }
            }
        }
    }

    // Collect unique groups (up to MAX_CHARS) & compute merged bounding boxes
    n_chars = 0;
    for (uint8_t i = 0; i < n_strokes && n_chars < MAX_CHARS; i++) {
        uint8_t g = st_grp[i];
        uint8_t seen = 0;
        for (uint8_t c = 0; c < n_chars; c++) if (grp_order[c] == g) { seen = 1; break; }
        if (seen) continue;
        uint8_t x0 = 255, y0 = 255, x1 = 0, y1 = 0;
        for (uint8_t k = 0; k < n_strokes; k++) {
            if (st_grp[k] != g) continue;
            if (st_x0[k] < x0) x0 = st_x0[k];
            if (st_x1[k] > x1) x1 = st_x1[k];
            if (st_y0[k] < y0) y0 = st_y0[k];
            if (st_y1[k] > y1) y1 = st_y1[k];
        }
        grp_order[n_chars] = g;
        grp_x0[n_chars] = x0; grp_y0[n_chars] = y0;
        grp_x1[n_chars] = x1; grp_y1[n_chars] = y1;
        n_chars++;
    }

    // Insertion sort characters left-to-right by (x0 + x1)
    for (uint8_t i = 1; i < n_chars; i++) {
        uint8_t g = grp_order[i], x0 = grp_x0[i], y0 = grp_y0[i], x1 = grp_x1[i], y1 = grp_y1[i];
        uint16_t key = (uint16_t)x0 + x1;
        int8_t j = (int8_t)i - 1;
        while (j >= 0 && ((uint16_t)grp_x0[j] + grp_x1[j]) > key) {
            grp_order[j + 1] = grp_order[j];
            grp_x0[j + 1] = grp_x0[j]; grp_y0[j + 1] = grp_y0[j];
            grp_x1[j + 1] = grp_x1[j]; grp_y1[j + 1] = grp_y1[j];
            j--;
        }
        grp_order[j + 1] = g;
        grp_x0[j + 1] = x0; grp_y0[j + 1] = y0;
        grp_x1[j + 1] = x1; grp_y1[j + 1] = y1;
    }
}

// ---- Step 2: 2-Layer LeNet-Tiny CNN (16x16 2-bit -> C3(8) -> Pool2 -> C3(24) -> Pool2 -> FC18) ----
static uint8_t bmp_get(uint8_t u, uint8_t v) {
    uint8_t *b = (v < 8) ? bmp2b_0 : bmp2b_1;
    uint8_t idx = (uint8_t)(((v & 7U) << 2) | (u >> 2));
    return (uint8_t)((b[idx] >> ((u & 3U) << 1)) & 3U);
}

static void bmp_set_max(uint8_t u, uint8_t v, uint8_t val) {
    uint8_t *b = (v < 8) ? bmp2b_0 : bmp2b_1;
    uint8_t idx = (uint8_t)(((v & 7U) << 2) | (u >> 2));
    uint8_t sh  = (uint8_t)((u & 3U) << 1);
    uint8_t cur = (uint8_t)((b[idx] >> sh) & 3U);
    if (val > cur) {
        b[idx] = (uint8_t)((b[idx] & ~(uint8_t)(3U << sh)) | (uint8_t)(val << sh));
    }
}

static void bmp_stamp(uint8_t u, uint8_t v) {
    bmp_set_max(u, v, 3);
    if (u + 1 < 16) bmp_set_max((uint8_t)(u + 1), v, 2);
    if (v + 1 < 16) bmp_set_max(u, (uint8_t)(v + 1), 2);
    if (u > 0)      bmp_set_max((uint8_t)(u - 1), v, 1);
    if (v > 0)      bmp_set_max(u, (uint8_t)(v - 1), 1);
}

static char classify_group(uint8_t ci) {
    uint8_t g   = grp_order[ci];
    uint8_t bx0 = grp_x0[ci], by0 = grp_y0[ci], bx1 = grp_x1[ci], by1 = grp_y1[ci];
    uint8_t bw  = (uint8_t)(bx1 - bx0);
    uint8_t bh  = (uint8_t)(by1 - by0);
    uint8_t span = (bw > bh) ? bw : bh;
    if (span < 4) span = 4;
    uint8_t off_x = (uint8_t)((13U - ((uint16_t)bw * 13U) / span) / 2U + 1U);
    uint8_t off_y = (uint8_t)((13U - ((uint16_t)bh * 13U) / span) / 2U + 1U);

    for (uint8_t i = 0; i < 32; i++) { bmp2b_0[i] = 0; bmp2b_1[i] = 0; }

    uint8_t n_st = 0;
    for (uint8_t si = 0; si < n_strokes; si++) {
        if (st_grp[si] != g) continue;
        n_st++;
        uint8_t p0 = st_off[si], p1 = st_off[si + 1];
        if (p1 <= p0) continue;
        if (p1 - p0 == 1) {
            uint8_t u = (uint8_t)(off_x + ((uint16_t)(pt_x[p0] - bx0) * 13U) / span);
            uint8_t v = (uint8_t)(off_y + ((uint16_t)(pt_y[p0] - by0) * 13U) / span);
            if (u > 15) u = 15;
            if (v > 15) v = 15;
            bmp_stamp(u, v);
            continue;
        }
        for (uint8_t k = p0; k + 1 < p1; k++) {
            int16_t u0 = (int16_t)(off_x + ((uint16_t)(pt_x[k] - bx0) * 13U) / span);
            int16_t v0 = (int16_t)(off_y + ((uint16_t)(pt_y[k] - by0) * 13U) / span);
            int16_t u1 = (int16_t)(off_x + ((uint16_t)(pt_x[k + 1] - bx0) * 13U) / span);
            int16_t v1 = (int16_t)(off_y + ((uint16_t)(pt_y[k + 1] - by0) * 13U) / span);
            if (u0 > 15) u0 = 15;
            if (v0 > 15) v0 = 15;
            if (u1 > 15) u1 = 15;
            if (v1 > 15) v1 = 15;
            int16_t dx = u1 - u0, dy = v1 - v0;
            int16_t adx = (dx < 0) ? -dx : dx;
            int16_t ady = (dy < 0) ? -dy : dy;
            int16_t steps = (adx > ady) ? adx : ady;
            if (steps < 1) steps = 1;
            for (int16_t s = 0; s <= steps; s++) {
                int16_t num_x = dx * s, num_y = dy * s;
                int16_t du = (num_x >= 0) ? (num_x / steps) : -(((-num_x) + steps - 1) / steps);
                int16_t dv = (num_y >= 0) ? (num_y / steps) : -(((-num_y) + steps - 1) / steps);
                bmp_stamp((uint8_t)(u0 + du), (uint8_t)(v0 + dv));
            }
        }
    }

    // Conv1 (3x3 valid, 1->8, ZERO multiplications!) + ReLU (>>4) + 2x2 MaxPool -> 7x7x8
    for (uint8_t py = 0; py < 7; py++) {
        uint8_t row_mask = 0;
        for (uint8_t px = 0; px < 7; px++) {
            uint8_t pbase = (uint8_t)(((py * 7U) + px) << 2);
            uint8_t any_nz = 0;
            for (uint8_t ch = 0; ch < CALC_C1_OUT; ch++) {
                uint8_t best = 0;
                for (uint8_t dy = 0; dy < 2; dy++) {
                    uint8_t oy = (uint8_t)((py << 1) + dy);
                    for (uint8_t dx = 0; dx < 2; dx++) {
                        uint8_t ox = (uint8_t)((px << 1) + dx);
                        int16_t acc = C1_B[ch];
                        uint8_t wi = 0;
                        for (uint8_t ky = 0; ky < 3; ky++) {
                            uint8_t vy = (uint8_t)(oy + ky);
                            for (uint8_t kx = 0; kx < 3; kx++, wi++) {
                                uint8_t pv = bmp_get((uint8_t)(ox + kx), vy);
                                if (pv) {
                                    int16_t w = (int16_t)C1_W[wi][ch];
                                    if (pv == 1) acc += w;
                                    else if (pv == 2) acc += (w << 1);
                                    else acc += w + (w << 1);
                                }
                            }
                        }
                        int16_t q = acc >> 4;
                        if (q > 127) q = 127;
                        if (q > (int16_t)best) best = (uint8_t)q;
                    }
                }
                if (best) any_nz = 1;
                if (ch < 4) p1_a[pbase + ch] = best;
                else        p1_b[pbase + (ch - 4)] = best;
            }
            if (any_nz) row_mask |= (uint8_t)(1U << px);
        }
        p1_nz[py] = row_mask;
    }

    // Streamed Conv2 (transposed C2_W_T + p1_nz empty-cell skip + __int24 acc) -> logits[18]
    for (uint8_t c = 0; c < CALC_OUT_DIM; c++) logits[c] = (int32_t)FC_B[c];

    uint8_t fidx = 0;
    for (uint8_t py = 0; py < 3; py++) {
        for (uint8_t px = 0; px < 3; px++) {
            for (uint8_t ch2 = 0; ch2 < CALC_C2_OUT; ch2++, fidx++) {
                const int8_t *w_ch = C2_W_T[ch2];
                uint8_t best = 0;
                for (uint8_t dy = 0; dy < 2; dy++) {
                    int8_t oy = (int8_t)((py << 1) + dy);
                    for (uint8_t dx = 0; dx < 2; dx++) {
                        int8_t ox = (int8_t)((px << 1) + dx);
                        fast_acc_t acc = (fast_acc_t)C2_B[ch2];
                        const int8_t *w = w_ch;
                        for (int8_t ky = 0; ky < 3; ky++) {
                            int8_t iy = oy + ky - 1;
                            if (iy < 0 || iy >= 7) { w += 24; continue; }
                            uint8_t rmask = p1_nz[(uint8_t)iy];
                            if (!rmask) { w += 24; continue; }
                            uint8_t y7 = (uint8_t)((uint8_t)iy * 7U);
                            for (int8_t kx = 0; kx < 3; kx++, w += 8) {
                                int8_t ix = ox + kx - 1;
                                if (ix < 0 || ix >= 7 || !(rmask & (uint8_t)(1U << (uint8_t)ix))) continue;
                                uint8_t pb = (uint8_t)((y7 + (uint8_t)ix) << 2);
                                uint8_t v;
                                v = p1_a[pb + 0]; if (v) acc += (int16_t)v * (int16_t)w[0];
                                v = p1_a[pb + 1]; if (v) acc += (int16_t)v * (int16_t)w[1];
                                v = p1_a[pb + 2]; if (v) acc += (int16_t)v * (int16_t)w[2];
                                v = p1_a[pb + 3]; if (v) acc += (int16_t)v * (int16_t)w[3];
                                v = p1_b[pb + 0]; if (v) acc += (int16_t)v * (int16_t)w[4];
                                v = p1_b[pb + 1]; if (v) acc += (int16_t)v * (int16_t)w[5];
                                v = p1_b[pb + 2]; if (v) acc += (int16_t)v * (int16_t)w[6];
                                v = p1_b[pb + 3]; if (v) acc += (int16_t)v * (int16_t)w[7];
                            }
                        }
                        int16_t q = (int16_t)(acc >> 8);
                        if (q > 127) q = 127;
                        if (q > (int16_t)best) best = (uint8_t)q;
                    }
                }
                if (best) {
                    const int8_t *fw = FC_W[fidx];
                    for (uint8_t c = 0; c < CALC_OUT_DIM; c++) {
                        logits[c] += (int16_t)best * (int16_t)fw[c];
                    }
                }
            }
        }
    }

    // Add 4 topological scalars (0..127)
    uint8_t topo[4];
    uint16_t t0 = (uint16_t)n_st * 32U;
    topo[0] = (t0 > 127) ? 127 : (uint8_t)t0;
    uint16_t t1 = ((uint16_t)bw * 64U) / (bh ? bh : 1U);
    topo[1] = (t1 > 127) ? 127 : (uint8_t)t1;
    uint16_t t2 = ((uint16_t)span * 127U) / (line_h ? line_h : 1U);
    topo[2] = (t2 > 127) ? 127 : (uint8_t)t2;
    int16_t cy = ((int16_t)by0 + (int16_t)by1) / 2;
    int16_t t3 = ((cy - (int16_t)line_y0) * 127) / (int16_t)(line_h ? line_h : 1);
    if (t3 < 0) t3 = 0;
    else if (t3 > 127) t3 = 127;
    topo[3] = (uint8_t)t3;

    for (uint8_t k = 0; k < 4; k++) {
        uint8_t tv = topo[k];
        if (!tv) continue;
        const int8_t *fw = FC_W[216 + k];
        for (uint8_t c = 0; c < CALC_OUT_DIM; c++) {
            logits[c] += (int16_t)tv * (int16_t)fw[c];
        }
    }

    uint8_t best_c = 0;
    int32_t best_sc = logits[0];
    for (uint8_t c = 1; c < CALC_OUT_DIM; c++) {
        if (logits[c] > best_sc) {
            best_sc = logits[c];
            best_c = c;
        }
    }
    return CALC_SYMS[best_c];
}

// ---- Step 3: Iterative Shunting-Yard Math Parser (Fixed-Point x100, 0 recursion for XC8!) ----
static uint8_t op_prec(char op) {
    if (op == '+' || op == '-') return 1;
    if (op == '*' || op == '/') return 2;
    if (op == 'u') return 3; // unary minus
    return 0;
}

static uint8_t apply_op(char op, int32_t *vs, uint8_t *vp) {
    if (op == 'u') {
        if (*vp < 1) return 1;
        vs[*vp - 1] = -vs[*vp - 1];
        return 0;
    }
    if (*vp < 2) return 1;
    int32_t r = vs[--(*vp)];
    int32_t l = vs[--(*vp)];
    if (op == '+') vs[(*vp)++] = l + r;
    else if (op == '-') vs[(*vp)++] = l - r;
    else if (op == '*') vs[(*vp)++] = (l * r) / 100L;
    else if (op == '/') {
        if (r == 0) return 2; // DIV0
        vs[(*vp)++] = (l * 100L) / r;
    } else return 1;
    return 0;
}

static int32_t eval_expression(uint8_t *out_status) {
    // Strip trailing '=' if user wrote one
    uint8_t len = n_chars;
    while (len > 0 && expr_buf[len - 1] == '=') len--;
    expr_buf[len] = '\0';
    if (len == 0) { *out_status = 1; return 0; }

    int32_t val_stk[10];
    char    op_stk[16];
    uint8_t vp = 0, op = 0;
    uint8_t expect_val = 1;
    uint8_t i = 0;

    while (i < len) {
        char c = expr_buf[i];
        if ((c >= '0' && c <= '9') || c == '.') {
            if (!expect_val || vp >= 10) { *out_status = 1; return 0; }
            int32_t whole = 0, frac = 0;
            uint8_t has_dig = 0;
            while (i < len && expr_buf[i] >= '0' && expr_buf[i] <= '9') {
                whole = whole * 10L + (expr_buf[i++] - '0');
                has_dig = 1;
            }
            if (i < len && expr_buf[i] == '.') {
                i++;
                int32_t mul = 10;
                while (i < len && expr_buf[i] >= '0' && expr_buf[i] <= '9') {
                    if (mul > 0) { frac += (int32_t)(expr_buf[i] - '0') * mul; mul /= 10; }
                    i++;
                    has_dig = 1;
                }
            }
            if (!has_dig) { *out_status = 1; return 0; }
            val_stk[vp++] = whole * 100L + frac;
            expect_val = 0;
        } else if (c == '(') {
            if (!expect_val || op >= 16) { *out_status = 1; return 0; }
            op_stk[op++] = '(';
            i++;
        } else if (c == ')') {
            if (expect_val) { *out_status = 1; return 0; }
            while (op > 0 && op_stk[op - 1] != '(') {
                uint8_t err = apply_op(op_stk[--op], val_stk, &vp);
                if (err) { *out_status = err; return 0; }
            }
            if (op == 0) { *out_status = 1; return 0; }
            op--; // pop '('
            i++;
            expect_val = 0;
        } else if (c == '+' || c == '-' || c == '*' || c == '/') {
            char cur_op = c;
            if (expect_val) {
                if (c == '-') cur_op = 'u';
                else if (c == '+') { i++; continue; }
                else { *out_status = 1; return 0; }
            }
            uint8_t cp = op_prec(cur_op);
            while (op > 0 && op_stk[op - 1] != '(' &&
                   ((cur_op != 'u' && op_prec(op_stk[op - 1]) >= cp) ||
                    (cur_op == 'u' && op_prec(op_stk[op - 1]) > cp))) {
                uint8_t err = apply_op(op_stk[--op], val_stk, &vp);
                if (err) { *out_status = err; return 0; }
            }
            if (op >= 16) { *out_status = 1; return 0; }
            op_stk[op++] = cur_op;
            i++;
            expect_val = 1;
        } else {
            *out_status = 1;
            return 0;
        }
    }
    if (expect_val) { *out_status = 1; return 0; }
    while (op > 0) {
        if (op_stk[op - 1] == '(') { *out_status = 1; return 0; }
        uint8_t err = apply_op(op_stk[--op], val_stk, &vp);
        if (err) { *out_status = err; return 0; }
    }
    if (vp != 1) { *out_status = 1; return 0; }
    *out_status = 0;
    return val_stk[0];
}

static uint16_t group_signature(uint8_t ci) {
    uint8_t g = grp_order[ci];
    uint16_t h = (uint16_t)grp_x0[ci] | ((uint16_t)grp_x1[ci] << 8);
    h ^= ((uint16_t)grp_y0[ci] << 2) ^ ((uint16_t)grp_y1[ci] << 10);
    for (uint8_t si = 0; si < n_strokes; si++) {
        if (st_grp[si] != g) continue;
        uint8_t p0 = st_off[si], p1 = st_off[si + 1];
        h = (uint16_t)((h * 33U) ^ (uint16_t)(p1 - p0) ^ ((uint16_t)pt_x[p0] << 4) ^ pt_y[p1 - 1]);
    }
    return h ? h : 1U;
}

static void cache_clear(void) {
    for (uint8_t i = 0; i < MAX_CHARS; i++) cache_sig[i] = 0;
    cache_lh = 0;
}

// ---- Main Loop ----
void main(void) {
    OSCCON = 0x70;
    OSCTUNEbits.PLLEN = 1;
    ADCON1 = 0x0F;
    T0CON  = 0x87; // Timer0 16-bit 1:256 -> 32 us/tick
    uart_init();
    oled_init();
    cache_clear();
    oled_show_boot();

    while (1) {
        uint8_t cmd = uart_rx();
        if (cmd == CMD_PING) {
            uart_tx('C');
        } else if (cmd == CMD_PROFILE) {
            uart_tx('C'); uart_tx(2); // Calc v2 (2L LeNet-Tiny + incremental cache)
            uart_tx((uint8_t)(last_eval_ticks & 0xFF));
            uart_tx((uint8_t)(last_eval_ticks >> 8));
            uart_tx(last_cnn_runs);
            uart_tx(n_chars);
        } else if (cmd == CMD_CLEAR) {
            cache_clear();
            oled_show_boot();
            uart_tx('K');
        } else if (cmd == CMD_EVAL) {
            uint8_t ns = uart_rx();
            n_strokes = 0;
            uint16_t tot = 0;
            st_off[0] = 0;
            for (uint8_t i = 0; i < ns; i++) {
                uint8_t np = uart_rx();
                uint8_t keep = (n_strokes < MAX_STROKES);
                uint8_t stored = 0;
                for (uint8_t k = 0; k < np; k++) {
                    uint8_t x = uart_rx();
                    uint8_t y = uart_rx();
                    if (keep && tot < MAX_PTS) {
                        pt_x[tot] = x;
                        pt_y[tot] = y;
                        tot++;
                        stored++;
                    }
                }
                if (keep && stored > 0) {
                    n_strokes++;
                    st_off[n_strokes] = (uint8_t)tot;
                }
            }
            uart_tx('A');

#ifdef __XC8
            TMR0H = 0; TMR0L = 0;
#endif
            segment_strokes();
            uint8_t dlh = (line_h > cache_lh) ? (uint8_t)(line_h - cache_lh) : (uint8_t)(cache_lh - line_h);
            if (dlh > 4) cache_clear();
            cache_lh = line_h;

            last_cnn_runs = 0;
            for (uint8_t c = 0; c < n_chars; c++) {
                uint16_t sig = group_signature(c);
                char found = 0;
                for (uint8_t j = 0; j < MAX_CHARS; j++) {
                    if (cache_sig[j] == sig) { found = cache_ch[j]; break; }
                }
                if (found) {
                    expr_buf[c] = found;
                } else {
                    expr_buf[c] = classify_group(c);
                    last_cnn_runs++;
                }
            }
            // Refresh cache with current characters
            for (uint8_t c = 0; c < MAX_CHARS; c++) {
                if (c < n_chars) {
                    cache_sig[c] = group_signature(c);
                    cache_ch[c]  = expr_buf[c];
                } else {
                    cache_sig[c] = 0;
                }
            }
            expr_buf[n_chars] = '\0';
#ifdef __XC8
            uint8_t tlo = TMR0L;
            last_eval_ticks = ((uint16_t)TMR0H << 8) | tlo;
#endif

            uint8_t status = 0;
            int32_t val_x100 = eval_expression(&status);
            oled_show_result(expr_buf, status, val_x100);

            // Reply: n_chars + [ascii, x0, y0, x1, y1]*n_chars + status(1B) + val_x100(4B LE)
            uart_tx(n_chars);
            for (uint8_t c = 0; c < n_chars; c++) {
                uart_tx((uint8_t)(expr_buf[c] ? expr_buf[c] : '='));
                uart_tx(grp_x0[c]);
                uart_tx(grp_y0[c]);
                uart_tx(grp_x1[c]);
                uart_tx(grp_y1[c]);
            }
            uart_tx(status);
            uint32_t uval = (uint32_t)val_x100;
            uart_tx((uint8_t)(uval & 0xFF));
            uart_tx((uint8_t)((uval >> 8) & 0xFF));
            uart_tx((uint8_t)((uval >> 16) & 0xFF));
            uart_tx((uint8_t)((uval >> 24) & 0xFF));
        }
    }
}

// Minimal zero-framebuffer I2C OLED driver for PIC18F4520 (RC3=SCL, RC4=SDA)
// Supports 1.3" SH1106 (OLED_COL_OFFSET=2) and SSD1306 (OLED_COL_OFFSET=0) at 0x78.
#ifndef OLED_H
#define OLED_H

#include <stdint.h>

#define OLED_ADDR       0x78
#define AT24_ADDR       0xA0   // AT24C02 (A0=A1=A2=GND), 256B external I2C EEPROM
#ifndef OLED_COL_OFFSET
#define OLED_COL_OFFSET 2   // 2 for 1.3" SH1106; change to 0 for SSD1306
#endif

#ifndef __XC8
// Host-side simulation stubs (no hardware I2C on host)
static inline void oled_init(void) {}
static inline uint8_t at24_probe(void) { return 0; }
static inline uint8_t at24_rd(uint8_t addr) { (void)addr; return 0; }
static inline void at24_wr(uint8_t addr, uint8_t val) { (void)addr; (void)val; }
static inline void oled_show_boot(uint8_t slots, uint8_t max_slots) { (void)slots; (void)max_slots; }
static inline void oled_show_reset(uint8_t max_slots) { (void)max_slots; }
static inline void oled_show_predict(uint8_t cls_ch, uint8_t score, uint8_t slots, uint8_t max_slots, uint8_t has_face, uint8_t mode_tag) {
    (void)cls_ch; (void)score; (void)slots; (void)max_slots; (void)has_face; (void)mode_tag;
}
static inline void oled_show_train(uint8_t cls, uint8_t status, uint8_t slots, uint8_t max_slots) {
    (void)cls; (void)status; (void)slots; (void)max_slots;
}
#else

// Provided by main.c (24x24 downsampled frame, pixel range 0..127)
static uint8_t get_px(uint8_t x, uint8_t y);

// ---- Hardware MSSP I2C (400 kHz @ 32 MHz, with timeout protection) ----
static void i2c_init(void) {
    TRISCbits.TRISC3 = 1;   // SCL
    TRISCbits.TRISC4 = 1;   // SDA
    SSPSTAT = 0x00;         // 400 kHz slew rate enabled
    SSPCON1 = 0x28;         // I2C Master mode, SSPEN=1
    SSPCON2 = 0x00;
    SSPADD  = 19;           // 32 MHz / (4 * 400 kHz) - 1 = 19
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

static void i2c_rstart(void) {
    i2c_wait();
    SSPCON2bits.RSEN = 1;
    uint16_t t = 2000;
    while (SSPCON2bits.RSEN && --t);
}

static uint8_t i2c_write_ack(uint8_t b) {
    i2c_wait();
    SSPBUF = b;
    uint16_t t = 2000;
    while (SSPSTATbits.BF && --t);
    i2c_wait();
    return (uint8_t)(t > 0 && !SSPCON2bits.ACKSTAT);
}

static uint8_t i2c_read_nack(void) {
    i2c_wait();
    SSPCON2bits.RCEN = 1;
    uint16_t t = 2000;
    while (!SSPSTATbits.BF && --t);
    uint8_t v = SSPBUF;
    i2c_wait();
    SSPCON2bits.ACKDT = 1; // NACK
    SSPCON2bits.ACKEN = 1;
    t = 2000;
    while (SSPCON2bits.ACKEN && --t);
    return v;
}

// ---- External AT24C02 (256B I2C EEPROM @ 0xA0, shares RC3/RC4 with OLED) ----
static uint8_t at24_probe(void) {
    i2c_start();
    uint8_t ok = i2c_write_ack(AT24_ADDR);
    i2c_stop();
    return ok;
}

static uint8_t at24_rd(uint8_t addr) {
    i2c_start();
    i2c_write(AT24_ADDR);
    i2c_write(addr);
    i2c_rstart();
    i2c_write(AT24_ADDR | 1);
    uint8_t v = i2c_read_nack();
    i2c_stop();
    return v;
}

static void at24_wr(uint8_t addr, uint8_t val) {
    if (at24_rd(addr) == val) return;
    i2c_start();
    i2c_write(AT24_ADDR);
    i2c_write(addr);
    i2c_write(val);
    i2c_stop();
    // ACK polling until internal ~5 ms write cycle completes (with timeout)
    for (uint16_t t = 0; t < 400; t++) {
        i2c_start();
        uint8_t ok = i2c_write_ack(AT24_ADDR);
        i2c_stop();
        if (ok) break;
    }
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
    i2c_write((uint8_t)(0xB0 | (page & 0x07)));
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
        for (uint8_t c = 0; c < 128; c++) i2c_write(0x00);
        i2c_stop();
    }
}

static void oled_init(void) {
    i2c_init();
    static const uint8_t INIT_SEQ[] = {
        0xAE,       // Display OFF
        0xD5, 0x80, // Clock divide
        0xA8, 0x3F, // Multiplex 1/64
        0xD3, 0x00, // Display offset 0
        0x40,       // Start line 0
        0x8D, 0x14, // Charge pump ON (SSD1306)
        0xAD, 0x8B, // DC-DC ON (SH1106)
        0xA1,       // Segment remap
        0xC8,       // COM scan direction
        0xDA, 0x12, // COM pins
        0x81, 0xCF, // Contrast
        0xD9, 0xF1, // Pre-charge
        0xDB, 0x40, // VCOMH
        0xA4,       // Resume RAM display
        0xA6,       // Normal display
        0xAF        // Display ON
    };
    for (uint8_t i = 0; i < sizeof(INIT_SEQ); i++) oled_cmd(INIT_SEQ[i]);
    oled_clear();
}

// ---- Compact 5x7 Font (ASCII 0x20..0x5A: space, symbols, 0-9, A-Z) ----
static const uint8_t FONT5X7[][5] = {
    {0x00,0x00,0x00,0x00,0x00}, // ' ' 0x20
    {0x00,0x00,0x5F,0x00,0x00}, // '!'
    {0x00,0x07,0x00,0x07,0x00}, // '"'
    {0x14,0x7F,0x14,0x7F,0x14}, // '#'
    {0x24,0x2A,0x7F,0x2A,0x12}, // '$'
    {0x23,0x13,0x08,0x64,0x62}, // '%'
    {0x36,0x49,0x55,0x22,0x50}, // '&'
    {0x00,0x05,0x03,0x00,0x00}, // '''
    {0x00,0x1C,0x22,0x41,0x00}, // '('
    {0x00,0x41,0x22,0x1C,0x00}, // ')'
    {0x14,0x08,0x3E,0x08,0x14}, // '*'
    {0x08,0x08,0x3E,0x08,0x08}, // '+'
    {0x00,0x50,0x30,0x00,0x00}, // ','
    {0x08,0x08,0x08,0x08,0x08}, // '-'
    {0x00,0x60,0x60,0x00,0x00}, // '.'
    {0x20,0x10,0x08,0x04,0x02}, // '/'
    {0x3E,0x51,0x49,0x45,0x3E}, // '0'
    {0x00,0x42,0x7F,0x40,0x00}, // '1'
    {0x42,0x61,0x51,0x49,0x46}, // '2'
    {0x21,0x41,0x45,0x4B,0x31}, // '3'
    {0x18,0x14,0x12,0x7F,0x10}, // '4'
    {0x27,0x45,0x45,0x45,0x39}, // '5'
    {0x3C,0x4A,0x49,0x49,0x30}, // '6'
    {0x01,0x71,0x09,0x05,0x03}, // '7'
    {0x36,0x49,0x49,0x49,0x36}, // '8'
    {0x06,0x49,0x49,0x29,0x1E}, // '9'
    {0x00,0x36,0x36,0x00,0x00}, // ':'
    {0x00,0x56,0x36,0x00,0x00}, // ';'
    {0x08,0x14,0x22,0x41,0x00}, // '<'
    {0x14,0x14,0x14,0x14,0x14}, // '='
    {0x00,0x41,0x22,0x14,0x08}, // '>'
    {0x02,0x01,0x51,0x09,0x06}, // '?'
    {0x32,0x49,0x79,0x41,0x3E}, // '@'
    {0x7E,0x11,0x11,0x11,0x7E}, // 'A'
    {0x7F,0x49,0x49,0x49,0x36}, // 'B'
    {0x3E,0x41,0x41,0x41,0x22}, // 'C'
    {0x7F,0x41,0x41,0x22,0x1C}, // 'D'
    {0x7F,0x49,0x49,0x49,0x41}, // 'E'
    {0x7F,0x09,0x09,0x09,0x01}, // 'F'
    {0x3E,0x41,0x49,0x49,0x7A}, // 'G'
    {0x7F,0x08,0x08,0x08,0x7F}, // 'H'
    {0x00,0x41,0x7F,0x41,0x00}, // 'I'
    {0x20,0x40,0x41,0x3F,0x01}, // 'J'
    {0x7F,0x08,0x14,0x22,0x41}, // 'K'
    {0x7F,0x40,0x40,0x40,0x40}, // 'L'
    {0x7F,0x02,0x0C,0x02,0x7F}, // 'M'
    {0x7F,0x04,0x08,0x10,0x7F}, // 'N'
    {0x3E,0x41,0x41,0x41,0x3E}, // 'O'
    {0x7F,0x09,0x09,0x09,0x06}, // 'P'
    {0x3E,0x41,0x51,0x21,0x5E}, // 'Q'
    {0x7F,0x09,0x19,0x29,0x46}, // 'R'
    {0x46,0x49,0x49,0x49,0x31}, // 'S'
    {0x01,0x01,0x7F,0x01,0x01}, // 'T'
    {0x3F,0x40,0x40,0x40,0x3F}, // 'U'
    {0x1F,0x20,0x40,0x20,0x1F}, // 'V'
    {0x3F,0x40,0x38,0x40,0x3F}, // 'W'
    {0x63,0x14,0x08,0x14,0x63}, // 'X'
    {0x07,0x08,0x70,0x08,0x07}, // 'Y'
    {0x61,0x51,0x49,0x45,0x43}  // 'Z'
};

static const uint8_t *font_glyph(char ch) {
    if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 'A');
    if (ch < 0x20 || ch > 0x5A) ch = '?';
    return FONT5X7[ch - 0x20];
}

// Draw 1x text on a single page, padded with spaces up to `width_cols`
static void oled_puts_pad(uint8_t page, uint8_t col, const char *s, uint8_t width_cols) {
    oled_set_pos(page, col);
    i2c_start();
    i2c_write(OLED_ADDR);
    i2c_write(0x40);
    uint8_t drawn = 0;
    while (*s && drawn + 6 <= width_cols) {
        const uint8_t *g = font_glyph(*s++);
        for (uint8_t i = 0; i < 5; i++) i2c_write(g[i]);
        i2c_write(0x00);
        drawn += 6;
    }
    while (drawn < width_cols) {
        i2c_write(0x00);
        drawn++;
    }
    i2c_stop();
}

// Expand 4 bits to 8 bits (2x vertical scaling)
static uint8_t stretch4(uint8_t nib) {
    uint8_t out = 0;
    if (nib & 1) out |= 0x03;
    if (nib & 2) out |= 0x0C;
    if (nib & 4) out |= 0x30;
    if (nib & 8) out |= 0xC0;
    return out;
}

// Draw 2x scaled text (12x16 per char) across `page` and `page+1`
static void oled_puts2x_pad(uint8_t page, uint8_t col, const char *s, uint8_t width_cols) {
    for (uint8_t half = 0; half < 2; half++) {
        oled_set_pos((uint8_t)(page + half), col);
        i2c_start();
        i2c_write(OLED_ADDR);
        i2c_write(0x40);
        uint8_t drawn = 0;
        const char *p = s;
        while (*p && drawn + 12 <= width_cols) {
            const uint8_t *g = font_glyph(*p++);
            for (uint8_t i = 0; i < 5; i++) {
                uint8_t b = stretch4(half ? (g[i] >> 4) : (g[i] & 0x0F));
                i2c_write(b);
                i2c_write(b);
            }
            i2c_write(0x00);
            i2c_write(0x00);
            drawn += 12;
        }
        while (drawn < width_cols) {
            i2c_write(0x00);
            drawn++;
        }
        i2c_stop();
    }
}

// Draw a 48x48 ordered-dithered face thumbnail on cols 2..49, pages 1..6
// with a 1-px frame at col 1, col 50, page 0 (bit 7), page 7 (bit 0).
static void oled_draw_face(void) {
    uint8_t vmin = 127, vmax = 0;
    for (uint8_t y = 0; y < 24; y++) {
        for (uint8_t x = 0; x < 24; x++) {
            uint8_t v = get_px(x, y);
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
    }
    uint8_t span = (vmax > vmin + 8) ? (uint8_t)(vmax - vmin) : 8;
    // 2x2 Bayer thresholds stretched across [vmin, vmax]: 1/5, 2/5, 3/5, 4/5
    uint8_t t0 = (uint8_t)(vmin + ((uint16_t)span * 1) / 5);
    uint8_t t1 = (uint8_t)(vmin + ((uint16_t)span * 2) / 5);
    uint8_t t2 = (uint8_t)(vmin + ((uint16_t)span * 3) / 5);
    uint8_t t3 = (uint8_t)(vmin + ((uint16_t)span * 4) / 5);

    // Top border (page 0, cols 1..50)
    oled_set_pos(0, 1);
    i2c_start();
    i2c_write(OLED_ADDR);
    i2c_write(0x40);
    for (uint8_t c = 0; c < 50; c++) i2c_write(0x80);
    i2c_stop();

    // 6 pages x 4 source rows (each source row -> 2 OLED rows = 8 bits/page)
    for (uint8_t p = 0; p < 6; p++) {
        oled_set_pos((uint8_t)(p + 1), 1);
        i2c_start();
        i2c_write(OLED_ADDR);
        i2c_write(0x40);
        i2c_write(0xFF); // left border
        uint8_t y0 = (uint8_t)(p * 4);
        for (uint8_t x = 0; x < 24; x++) {
            uint8_t c0 = 0, c1 = 0;
            for (uint8_t dy = 0; dy < 4; dy++) {
                uint8_t v = get_px(x, (uint8_t)(y0 + dy));
                uint8_t sh = (uint8_t)(dy * 2);
                // Bayer 2x2: [t0, t2; t3, t1]
                if (v > t0) c0 |= (uint8_t)(1U << sh);
                if (v > t3) c0 |= (uint8_t)(2U << sh);
                if (v > t2) c1 |= (uint8_t)(1U << sh);
                if (v > t1) c1 |= (uint8_t)(2U << sh);
            }
            i2c_write(c0);
            i2c_write(c1);
        }
        i2c_write(0xFF); // right border
        i2c_stop();
    }

    // Bottom border (page 7, cols 1..50)
    oled_set_pos(7, 1);
    i2c_start();
    i2c_write(OLED_ADDR);
    i2c_write(0x40);
    for (uint8_t c = 0; c < 50; c++) i2c_write(0x01);
    i2c_stop();
}

// Draw similarity progress bar (0..100%) on right panel (cols 56..123, 68 px)
static void oled_draw_bar(uint8_t page, uint8_t pct) {
    if (pct > 100) pct = 100;
    uint8_t fill = (uint8_t)(((uint16_t)pct * 64) / 100);
    uint8_t th_x = (uint8_t)(((uint16_t)OPENSET_TH * 64) / 100);
    oled_set_pos(page, 56);
    i2c_start();
    i2c_write(OLED_ADDR);
    i2c_write(0x40);
    i2c_write(0x7E); // left cap
    for (uint8_t i = 0; i < 64; i++) {
        uint8_t b = 0x42; // top & bottom border
        if (i < fill) b |= 0x3C;
        if (i == th_x) b ^= 0x7E; // threshold marker
        i2c_write(b);
    }
    i2c_write(0x7E); // right cap
    i2c_stop();
}

static void fmt_u8(char *buf, uint8_t v) {
    if (v >= 100) {
        buf[0] = '1'; buf[1] = '0'; buf[2] = '0'; buf[3] = '\0';
    } else if (v >= 10) {
        buf[0] = (char)('0' + v / 10);
        buf[1] = (char)('0' + v % 10);
        buf[2] = '\0';
    } else {
        buf[0] = (char)('0' + v);
        buf[1] = '\0';
    }
}

static void oled_show_footer(uint8_t slots, uint8_t max_slots, const char *tag) {
    char line[13];
    uint8_t i = 0;
    while (*tag && i < 6) line[i++] = *tag++;
    while (i < 6) line[i++] = ' ';
    line[i++] = (char)('0' + slots / 10);
    line[i++] = (char)('0' + slots % 10);
    line[i++] = '/';
    line[i++] = (char)('0' + max_slots / 10);
    line[i++] = (char)('0' + max_slots % 10);
    line[i] = '\0';
    oled_puts_pad(7, 56, line, 72);
}

static void oled_show_boot(uint8_t slots, uint8_t max_slots) {
    oled_clear();
    oled_puts_pad(0, 4, "PIC18F4520 FACE V22", 120);
    oled_puts2x_pad(2, 16, "READY", 96);
    oled_puts_pad(5, 4, max_slots > 10 ? "RESMLP512+LBP 20" : "RESMLP512+LBP 10", 120);
    oled_show_footer(slots, max_slots, "SLOTS");
}

static void oled_show_reset(uint8_t max_slots) {
    oled_clear();
    oled_puts_pad(0, 56, "EEPROM", 72);
    oled_puts2x_pad(2, 56, "RESET", 72);
    oled_puts_pad(5, 56, "CLEARED", 72);
    oled_show_footer(0, max_slots, "SLOTS");
}

static void oled_show_predict(uint8_t cls_ch, uint8_t score, uint8_t slots, uint8_t max_slots, uint8_t has_face, uint8_t mode_tag) {
    oled_draw_face();
    oled_puts_pad(0, 56, has_face ? "FACE ID" : "PICO", 72);

    if (!has_face) {
        oled_puts2x_pad(2, 56, "NONE", 72);
        oled_puts_pad(5, 56, "NO FACE", 72);
        oled_puts_pad(6, 56, "", 72);
        oled_show_footer(slots, max_slots, "PICO");
        return;
    }

    char big[7];
    if (cls_ch == '?') {
        big[0]='U'; big[1]='N'; big[2]='K'; big[3]='?'; big[4]='\0';
    } else {
        big[0]='I'; big[1]='D'; big[2]=' '; big[3]=(char)cls_ch; big[4]='\0';
    }
    oled_puts2x_pad(2, 56, big, 72);

    char sline[13] = "SIM: ";
    fmt_u8(sline + 5, score);
    uint8_t n = 5;
    while (sline[n]) n++;
    sline[n++] = '%';
    sline[n] = '\0';
    oled_puts_pad(5, 56, sline, 72);

    oled_draw_bar(6, score);
    oled_show_footer(slots, max_slots, mode_tag == 2 ? "48X48" : (mode_tag == 1 ? "GLANCE" : "24X24"));
}

static void oled_show_train(uint8_t cls, uint8_t status, uint8_t slots, uint8_t max_slots) {
    oled_draw_face();
    oled_puts_pad(0, 56, "ENROLL", 72);

    char big[7] = {'I','D',' ', (char)('0' + cls), '\0'};
    oled_puts2x_pad(2, 56, big, 72);

    if (status == 0) {
        oled_puts_pad(5, 56, "EEPROM FULL", 72);
    } else if (status == 254) {
        oled_puts_pad(5, 56, "REJECTED", 72);
    } else {
        char ok[13] = "OK VEC ";
        ok[7] = (char)('0' + (status >> 5));
        ok[8] = '\0';
        oled_puts_pad(5, 56, ok, 72);
    }
    oled_puts_pad(6, 56, "", 72);
    oled_show_footer(slots, max_slots, "SAVED");
}

#endif
#endif

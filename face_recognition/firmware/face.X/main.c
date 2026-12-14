// PIC18F4520 v22: Dual 512d->24(ReLU)->24 ResMLP (Oval 5x5 d=2 CW 256d + Oval Bit-LBP 3x3 256d)
//   No on-chip Haar: PC manual guide mask frames centered 48x48 directly.
//   Trained on SCUT-700 2.5D+Glasses + LFW-260 + YaleB-38 + Olivetti-25 (full INT8 12.8KB Flash).
//   Storage: Dual EEPROM (Internal 256B + AT24C02 256B = 20 slots, EE_MAGIC=0xB0) + 1.3" I2C OLED.
#pragma config OSC = INTIO67, FCMEN = OFF, IESO = OFF
#pragma config PWRT = ON, BOREN = OFF, WDT = OFF
#pragma config MCLRE = ON, LPT1OSC = OFF, PBADEN = OFF
#pragma config STVREN = ON, LVP = OFF, XINST = OFF

#include <xc.h>
#include <stdint.h>
#include "f.h"

#define _XTAL_FREQ  32000000UL

// UART Commands
#define CMD_PING       0xA0
#define CMD_RESET      0xA3
#define CMD_PROFILE    0xA5
#define TRAIN48_V15    0xAB
#define PREDICT48_V15  0xAC
#define CMD_SCORES     0xAE

// Calibrated Open-Set thresholds for v22
#ifndef OPENSET_TH
#define OPENSET_TH      56
#define HOLD_TH         48
#define MIN_GAP         5
#endif

// Dual EEPROM layout (512B total when AT24C02 @ 0xA0 is connected on RC3/RC4):
//   Internal 256B: [0]=0xB0 magic, [1]=count(0..20), [2..251]=slots 0..9
//   AT24C02  256B: [2..251]=slots 10..19, auto-detected at boot
#ifndef EE_MAGIC
#define EE_MAGIC    0xB0
#endif
#define INT_SLOTS   10
#define SLOT_BYTES  (1 + EMB_OUT_DIM)

#include "oled.h"

static uint8_t max_slots = INT_SLOTS;
static uint8_t hold_cls = 0xFF, hold_ttl = 0;

uint8_t frame0[192], frame1[192], frame2[192]; // 576B: 24x24 thumbnail for OLED & flat-wall check
static uint8_t lb0[48], lb1[48], lb2[48], lb3[48], lb4[48];
static uint8_t * const lbuf[5] = {lb0, lb1, lb2, lb3, lb4}; // 240B: 5-line rolling buffer
static union {
    uint16_t rcells[4][16];                    // 128B: 5x5 d=2 band accumulator
    int32_t  z1[EMB_OUT_DIM];                  // 96B: ResMLP Layer-1 cache during finalize
} stage_buf;
#define rcells stage_buf.rcells
#define z1_buf stage_buf.z1
static uint8_t lbp_cells[4][16];               // 64B: 3x3 Bit-LBP band accumulator (max 121 <= 127)
static int32_t projection[EMB_OUT_DIM];        // 96B
int8_t emb[EMB_OUT_DIM];                       // 24B

// ---- Profiling (Timer0 16-bit Fosc/4 / 256 -> 32 us/tick) ----
static uint32_t ticks[4];
static uint16_t last_tick;
static uint8_t shift_count;

static void mark(uint8_t phase) {
    uint8_t lo = TMR0L;
    uint16_t now = ((uint16_t)TMR0H << 8) | lo;
    ticks[phase] += (uint16_t)(now - last_tick);
    last_tick = now;
}

static void begin_profile(void) {
    for (uint8_t i = 0; i < 4; i++) ticks[i] = 0;
    shift_count = 1;
    TMR0H = 0;
    TMR0L = 0;
    last_tick = 0;
}

// ---- UART (115200 bps @ 32 MHz, BRG16=1 BRGH=1 SPBRG=68 -> 115942 bps, +0.64%) ----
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

// ---- Dual EEPROM (Internal 256B + AT24C02 256B) ----
static uint8_t eeprom_rd(uint8_t addr) {
    EEADR = addr;
    EECON1bits.EEPGD = 0;
    EECON1bits.CFGS  = 0;
    EECON1bits.RD    = 1;
    return EEDATA;
}

static void eeprom_wr(uint8_t addr, uint8_t val) {
    if (eeprom_rd(addr) == val) return;
    EEADR  = addr;
    EEDATA = val;
    EECON1bits.EEPGD = 0;
    EECON1bits.CFGS  = 0;
    EECON1bits.WREN  = 1;
    INTCONbits.GIE   = 0;
    EECON2 = 0x55;
    EECON2 = 0xAA;
    EECON1bits.WR    = 1;
    while (EECON1bits.WR);
    EECON1bits.WREN  = 0;
}

static uint8_t ee_get_count(void) {
    if (eeprom_rd(0) != EE_MAGIC) {
        eeprom_wr(0, EE_MAGIC);
        eeprom_wr(1, 0);
        return 0;
    }
    uint8_t c = eeprom_rd(1);
    return (c > max_slots) ? 0 : c;
}

static void ee_reset_all(void) {
    eeprom_wr(0, EE_MAGIC);
    eeprom_wr(1, 0);
}

static uint8_t slot_rd(uint8_t slot, uint8_t off) {
    if (slot < INT_SLOTS) return eeprom_rd((uint8_t)(2 + slot * SLOT_BYTES + off));
    return at24_rd((uint8_t)(2 + (slot - INT_SLOTS) * SLOT_BYTES + off));
}

static void slot_wr(uint8_t slot, uint8_t off, uint8_t val) {
    if (slot < INT_SLOTS) eeprom_wr((uint8_t)(2 + slot * SLOT_BYTES + off), val);
    else at24_wr((uint8_t)(2 + (slot - INT_SLOTS) * SLOT_BYTES + off), val);
}

// ---- Split 24x24 Frame Access ----
static void set_px(uint16_t i, uint8_t v) {
    if (i < 192) frame0[i] = v;
    else if (i < 384) frame1[i - 192] = v;
    else frame2[i - 384] = v;
}

static uint8_t get_px(uint8_t x, uint8_t y) {
    uint8_t r = y & 7;
    uint8_t idx = (uint8_t)((r << 4) + (r << 3) + x);
    if (y < 8) return frame0[idx];
    if (y < 16) return frame1[idx];
    return frame2[idx];
}

static uint16_t isqrt32(uint32_t n) {
    uint32_t res = 0, bit = 1UL << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return (uint16_t)res;
}

static uint16_t frame_variation(void) {
    uint16_t variation = 0;
    for (uint8_t y = 0; y < 24; y += 2) {
        uint8_t prev = get_px(0, y);
        for (uint8_t x = 1; x < 24; x++) {
            uint8_t v = get_px(x, y);
            variation += (v > prev) ? (uint16_t)(v - prev) : (uint16_t)(prev - v);
            prev = v;
        }
    }
    return variation;
}

// ---- Stage-2 5x5 d=2 Edges + 3x3 Bit-LBP + Shared CellNorm Projection ----
static void accum_lbp_3x3(const uint8_t *t, const uint8_t *m, const uint8_t *b, uint8_t *lbp) {
    uint8_t c = m[1];
#define LBP_STEP(ch, nbr) lbp[((nbr) >= c) ? (2 * (ch)) : (2 * (ch) + 1)]++
    LBP_STEP(0, t[0]); LBP_STEP(1, t[1]); LBP_STEP(2, t[2]); LBP_STEP(3, m[2]);
    LBP_STEP(4, b[2]); LBP_STEP(5, b[1]); LBP_STEP(6, b[0]); LBP_STEP(7, m[0]);
#undef LBP_STEP
}

#define ADD_EDGE_PAIR(n, expr) do { \
    int16_t z = (expr); \
    uint16_t mag = (uint16_t)((z > 0) ? z : -z); \
    mag >>= 1; \
    cells[2 * (n) + ((z > 0) ? 0 : 1)] += mag; \
} while (0)

static void edges_d2_3x3(const uint8_t *rt, const uint8_t *rm, const uint8_t *rb, uint16_t *cells) {
    int16_t a = rt[0], b = rt[2], c = rt[4];
    int16_t d = rm[0], e = rm[2], f = rm[4];
    int16_t g = rb[0], h = rb[2], i = rb[4];
    int16_t total = a + b + c + d + e + f + g + h + i;
    ADD_EDGE_PAIR(0, c - a + 2 * (f - d) + i - g);
    ADD_EDGE_PAIR(1, g + h + h + i - a - b - b - c);
    ADD_EDGE_PAIR(2, d - b + 2 * (g - c) + h - f);
    ADD_EDGE_PAIR(3, 2 * (i - a) + h + f - b - d);
    ADD_EDGE_PAIR(4, 9 * e - total);
    ADD_EDGE_PAIR(5, 3 * (b + e + h) - total);
    ADD_EDGE_PAIR(6, 3 * (d + e + f) - total);
    ADD_EDGE_PAIR(7, c + g - a - i);
}

static void normalize(void) {
    uint32_t sq = 0;
    uint8_t shift = 0;
    for (uint8_t d = 0; d < EMB_OUT_DIM; d++) {
        int32_t x = projection[d];
        if (x < 0) x = -x;
        while ((x >> shift) > 13000L) shift++;
    }
    for (uint8_t d = 0; d < EMB_OUT_DIM; d++) {
        projection[d] >>= shift;
        sq += (uint32_t)(projection[d] * projection[d]);
    }
    uint16_t norm = isqrt32(sq);
    if (norm < 1) norm = 1;
    for (uint8_t d = 0; d < EMB_OUT_DIM; d++) {
        int32_t v = ((int32_t)projection[d] * 120L) / (int32_t)norm;
        if (v > 127) v = 127;
        else if (v < -127) v = -127;
        emb[d] = (int8_t)v;
    }
}

static void flush_q16_mac(const uint8_t *q, uint8_t scale2,
                          uint16_t *feat_idx, uint32_t *sq_total) {
    uint32_t csq = 0;
    for (uint8_t c = 0; c < 16; c++) csq += (uint16_t)q[c] * (uint16_t)q[c];
    uint16_t cn = (uint16_t)(isqrt32(csq) + 16U); // HOG noise-floor eps=16
    for (uint8_t c = 0; c < 16; c++) {
        uint16_t vn = (uint16_t)(((uint32_t)q[c] * 64UL) / cn);
        int16_t v = (vn > 127) ? 127 : (int16_t)vn;
        if (scale2) {
            v <<= 1;
            if (v > 127) v = 127;
        }
        if (v) {
            *sq_total += (uint32_t)v * (uint32_t)v;
            const int8_t *w = W_EMB_T[*feat_idx];
#define MAC(k) projection[k] += v * (*w++)
            MAC(0);  MAC(1);  MAC(2);  MAC(3);  MAC(4);  MAC(5);
            MAC(6);  MAC(7);  MAC(8);  MAC(9);  MAC(10); MAC(11);
            MAC(12); MAC(13); MAC(14); MAC(15); MAC(16); MAC(17);
            MAC(18); MAC(19); MAC(20); MAC(21); MAC(22); MAC(23);
#undef MAC
        }
        (*feat_idx)++;
    }
}

static void finalize_projection(uint32_t sq_total, const int32_t *b_vec) {
    uint16_t n = isqrt32(sq_total);
    if (n < 1) n = 1;
    for (uint8_t d = 0; d < EMB_OUT_DIM; d++) {
        projection[d] = (projection[d] - ((b_vec[d] * (int32_t)n) >> 8)) >> 4;
    }
#ifdef HAS_RESMLP
    for (uint8_t d = 0; d < EMB_OUT_DIM; d++) z1_buf[d] = projection[d];
    for (uint8_t k = 0; k < EMB_OUT_DIM; k++) {
        int32_t acc = z1_buf[k] * (int32_t)W2_SKIP + ((B2_EMB[k] * (int32_t)n) >> 8);
        for (uint8_t j = 0; j < EMB_OUT_DIM; j++) {
            if (z1_buf[j] > 0) acc += z1_buf[j] * (int32_t)W2_EMB[j][k];
        }
        projection[k] = acc >> 7;
    }
#endif
    normalize();
}

// Stage 2: 48x48 5-line streaming Dual 512d (5x5 d=2 4x4 CW 256d + 3x3 Bit-LBP 4x4 256d) -> 24d
static void stream_rx_and_extract_48(void) {
    for (uint8_t d = 0; d < EMB_OUT_DIM; d++) projection[d] = 0;
    for (uint8_t gx = 0; gx < 4; gx++) {
        for (uint8_t c = 0; c < 16; c++) {
            rcells[gx][c] = 0;
            lbp_cells[gx][c] = 0;
        }
    }

    uint32_t sq_total = 0;
    uint16_t feat_idx = 0;
    uint16_t lbp_idx = 256;
    uint8_t ring_idx = 0;
    uint8_t band_row = 0;
    uint8_t band_idx = 0;

    begin_profile();
    uart_tx('R'); // Ready for row 0

    for (uint8_t y = 0; y < 48; y++) {
        uint8_t *cur = lbuf[ring_idx];
        if ((y & 1) == 0) {
            for (uint8_t bx = 0; bx < 24; bx++) {
                cur[bx * 2]     = uart_rx() >> 1;
                cur[bx * 2 + 1] = uart_rx() >> 1;
            }
        } else {
            uint8_t prev_r = (ring_idx == 0) ? 4 : (uint8_t)(ring_idx - 1);
            const uint8_t *prev = lbuf[prev_r];
            uint16_t base = (uint16_t)(y >> 1) * 24;
            for (uint8_t bx = 0; bx < 24; bx++) {
                uint8_t c0 = uart_rx() >> 1;
                uint8_t c1 = uart_rx() >> 1;
                cur[bx * 2]     = c0;
                cur[bx * 2 + 1] = c1;
                set_px(base + bx, (uint8_t)(((uint16_t)prev[bx * 2] + prev[bx * 2 + 1] + c0 + c1) >> 2));
            }
        }
        mark(1);

        if (y >= 4) {
            uint8_t gy = (uint8_t)(y - 4);
            uint8_t xlo = OVAL_XLO[gy];
            if (xlo <= 21) {
                uint8_t xhi = (uint8_t)(43 - xlo);
                uint8_t i_top = (ring_idx + 1 >= 5) ? (uint8_t)(ring_idx - 4) : (uint8_t)(ring_idx + 1);
                uint8_t i_t1  = (ring_idx + 2 >= 5) ? (uint8_t)(ring_idx - 3) : (uint8_t)(ring_idx + 2);
                uint8_t i_mid = (ring_idx + 3 >= 5) ? (uint8_t)(ring_idx - 2) : (uint8_t)(ring_idx + 3);
                uint8_t i_b1  = (ring_idx + 4 >= 5) ? (uint8_t)(ring_idx - 1) : (uint8_t)(ring_idx + 4);
                const uint8_t *rt  = lbuf[i_top];
                const uint8_t *rt1 = lbuf[i_t1];
                const uint8_t *rm  = lbuf[i_mid];
                const uint8_t *rb1 = lbuf[i_b1];
                const uint8_t *rb  = cur;

                uint8_t rx = 0;
                for (uint8_t gx = 0; gx < 4; gx++) {
                    uint16_t *cell = rcells[gx];
                    uint8_t *lbp = lbp_cells[gx];
                    for (uint8_t dx = 0; dx < 11; dx++, rx++) {
                        if (rx >= xlo && rx <= xhi) {
                            edges_d2_3x3(rt + rx, rm + rx, rb + rx, cell);
                            accum_lbp_3x3(rt1 + rx + 1, rm + rx + 1, rb1 + rx + 1, lbp);
                        }
                    }
                }
            }

            band_row++;
            if (band_row == 11) {
                band_row = 0;
                uint8_t mid_y = (band_idx == 1 || band_idx == 2);
                for (uint8_t gx = 0; gx < 4; gx++) {
                    uint8_t q[16];
                    for (uint8_t c = 0; c < 16; c++) {
                        uint16_t raw_q = rcells[gx][c] >> 7;
                        rcells[gx][c] = 0;
                        q[c] = (raw_q > 127) ? 127 : (uint8_t)raw_q;
                    }
                    uint8_t scale2 = (mid_y && (gx == 1 || gx == 2));
                    flush_q16_mac(q, scale2, &feat_idx, &sq_total);
                }
                for (uint8_t gx = 0; gx < 4; gx++) {
                    flush_q16_mac(lbp_cells[gx], 0, &lbp_idx, &sq_total);
                    for (uint8_t c = 0; c < 16; c++) lbp_cells[gx][c] = 0;
                }
                band_idx++;
            }
        }
        mark(2);

        ring_idx++;
        if (ring_idx == 5) ring_idx = 0;
        uart_tx(y == 47 ? 'A' : 'R');
    }

    finalize_projection(sq_total, B_EMB);
    mark(2);
}

// ---- Dual EEPROM Enrollment & Open-Set Prediction with Hysteresis ----
static int32_t similarity_slot(uint8_t slot) {
    int32_t dot = 0;
    for (uint8_t d = 0; d < EMB_OUT_DIM; d++)
        dot += (int16_t)emb[d] * (int8_t)slot_rd(slot, (uint8_t)(1 + d));
    return dot;
}

static void find_best_slot(uint8_t total, int32_t *out_best, int32_t *out_second,
                           uint8_t *out_cls, uint8_t *out_has_other) {
    int32_t best_dot = 0, second = 0;
    uint8_t best_cls = 0, first_cls = slot_rd(0, 0), has_other = 0;
    for (uint8_t i = 0; i < total; i++) {
        uint8_t c = slot_rd(i, 0);
        if (c != first_cls) has_other = 1;
        int32_t dot = similarity_slot(i);
        if (dot > best_dot) {
            if (c != best_cls) second = best_dot;
            best_dot = dot;
            best_cls = c;
        } else if (c != best_cls && dot > second) {
            second = dot;
        }
    }
    *out_best = best_dot;
    *out_second = second;
    *out_cls = best_cls;
    *out_has_other = has_other;
}

static uint8_t enroll_slot(uint8_t cls) {
    uint8_t cnt = ee_get_count(), target = cnt, matches = 0;
    uint8_t valid = 0;
    for (uint8_t d = 0; d < EMB_OUT_DIM; d++) valid |= (uint8_t)emb[d];
    if (!valid) return 254;
    int32_t best = -2147483647L;
    for (uint8_t i = 0; i < cnt; i++) {
        if (slot_rd(i, 0) != cls) continue;
        matches++;
        int32_t score = similarity_slot(i);
        if (score > best) { best = score; target = i; }
    }
    uint8_t per_cls_cap = (max_slots > INT_SLOTS) ? 4 : 2;
    if (matches < per_cls_cap && best < 82L * 144 && cnt < max_slots) target = cnt;
    if (target == max_slots) return 0;
    if (target < cnt) {
        for (uint8_t d = 0; d < EMB_OUT_DIM; d++)
            projection[d] = (int16_t)emb[d] + (int8_t)slot_rd(target, (uint8_t)(1 + d));
        if (best < 0) return 254;
        normalize();
    }
    slot_wr(target, 0, cls);
    for (uint8_t d = 0; d < EMB_OUT_DIM; d++) slot_wr(target, (uint8_t)(1 + d), (uint8_t)emb[d]);
    if (target == cnt) {
        eeprom_wr(1, (uint8_t)(cnt + 1));
        matches++;
    }
    return (uint8_t)((matches << 5) | (max_slots - ee_get_count()));
}

static void predict_openset(uint8_t *out_cls_char, uint8_t *out_sim_pct) {
    uint8_t total = ee_get_count();
    if (total == 0) {
        hold_cls = 0xFF; hold_ttl = 0;
        *out_cls_char = '?'; *out_sim_pct = 0;
        return;
    }
    int32_t best_dot = 0, second = 0;
    uint8_t best_cls = 0, has_other = 0;
    find_best_slot(total, &best_dot, &second, &best_cls, &has_other);
    mark(3);
    int32_t pct = (best_dot > 0) ? (best_dot / 144L) : 0;
    if (pct > 100L) pct = 100L;
    *out_sim_pct = (uint8_t)pct;

    int32_t gap = best_dot - second;
    if (pct >= OPENSET_TH && gap >= MIN_GAP * 144L) {
        hold_cls = best_cls; hold_ttl = 2;
        *out_cls_char = (uint8_t)('0' + best_cls);
    } else if (hold_ttl && best_cls == hold_cls && pct >= HOLD_TH && gap >= 3L * 144L) {
        hold_ttl--;
        *out_cls_char = (uint8_t)('0' + hold_cls);
    } else {
        hold_cls = 0xFF; hold_ttl = 0;
        *out_cls_char = '?';
    }
}

// ---- Main Loop ----
void main(void) {
    OSCCON = 0x70;
    OSCTUNEbits.PLLEN = 1;
    ADCON1 = 0x0F;
    T0CON  = 0x87;
    uart_init();
    oled_init();
    max_slots = at24_probe() ? 20 : INT_SLOTS;
    uint8_t init_slots = ee_get_count();
    oled_show_boot(init_slots, max_slots);

    while (1) {
        uint8_t cmd = uart_rx();

        if (cmd == CMD_PING) {
            uart_tx('P');
        } else if (cmd == CMD_PROFILE) {
            uart_tx('V'); uart_tx(22);
            for (uint8_t i = 0; i < 4; i++)
                for (uint8_t j = 0; j < 4; j++) uart_tx((uint8_t)(ticks[i] >> (8 * j)));
            uart_tx(max_slots); uart_tx(shift_count);
            for (uint8_t j = 0; j < 4; j++) uart_tx(0);
        } else if (cmd == CMD_RESET) {
            ee_reset_all();
            hold_cls = 0xFF; hold_ttl = 0;
            oled_show_reset(max_slots);
            uart_tx('K');
        } else if (cmd == TRAIN48_V15) {
            // Stage 2B: Direct green-box 48x48 enroll
            uint8_t cls = uart_rx();
            stream_rx_and_extract_48();
            uint8_t ok = (frame_variation() >= 120) ? 1 : 0;
            uint8_t cls_cnt = 0;
            if (!ok) {
                cls_cnt = 254;
                oled_show_predict('?', 0, ee_get_count(), max_slots, 0, 2);
            } else if (cls <= 9) {
                cls_cnt = enroll_slot(cls);
                hold_cls = 0xFF; hold_ttl = 0;
                mark(3);
                oled_show_train(cls, cls_cnt, ee_get_count(), max_slots);
            }
            uart_tx(0); uart_tx(0); uart_tx(ok ? 24 : 0);
            uart_tx(cls_cnt);
        } else if (cmd == PREDICT48_V15) {
            // Stage 2B: Direct green-box 48x48 predict
            stream_rx_and_extract_48();
            uint8_t ok = (frame_variation() >= 120) ? 1 : 0;
            uint8_t pred_ch = '?', sim_pct = 0;
            if (!ok) {
                if (hold_ttl) hold_ttl--;
                if (!hold_ttl) hold_cls = 0xFF;
                oled_show_predict('?', 0, ee_get_count(), max_slots, 0, 2);
                uart_tx(0); uart_tx(0); uart_tx(0);
                uart_tx('?'); uart_tx(0);
            } else {
                predict_openset(&pred_ch, &sim_pct);
                oled_show_predict(pred_ch, sim_pct, ee_get_count(), max_slots, 1, 2);
                uart_tx(0); uart_tx(0); uart_tx(24);
                uart_tx(pred_ch); uart_tx(sim_pct);
            }
        } else if (cmd == CMD_SCORES) {
            uint8_t sc[10];
            for (uint8_t c = 0; c < 10; c++) sc[c] = 255;
            uint8_t total = ee_get_count();
            for (uint8_t i = 0; i < total; i++) {
                uint8_t c = slot_rd(i, 0);
                if (c < 10) {
                    int32_t dot = similarity_slot(i);
                    uint8_t pct = (dot > 0) ? (uint8_t)((dot / 144L > 100L) ? 100 : (dot / 144L)) : 0;
                    if (sc[c] == 255 || pct > sc[c]) sc[c] = pct;
                }
            }
            for (uint8_t c = 0; c < 10; c++) uart_tx(sc[c]);
        }
    }
}

/*
 * pic_ref.c - Bit-exact host wrapper for the LCD-Integration baseline PIC18F4520
 * recognition pipeline (original cell*8 Img_PrepareMargin + Max Gap).
 *
 * Build shared library (macOS):
 *   cc -O2 -Wall -Wextra -shared -fPIC -I../firmware \
 *      pic_ref.c ../firmware/mlp_run.c -o libpic_ref.dylib
 */

#include <stdint.h>
#include <string.h>

/* Include ink_map.c directly so we can load/dump the static ink[512] buffer
 * without modifying firmware/ink_map.c. */
#include "../firmware/ink_map.c"
#include "img_prep.h"
#include "mlp_run.h"

/* Preserved baseline Img_PrepareMargin from LCD-Integration for offline A/B comparison. */
static uint8_t Baseline_Img_PrepareMargin(uint8_t out[IMG_PIXELS], uint8_t divisor)
{
    uint8_t x, y, i, j, u, v;
    uint8_t xmin = 64, ymin = 64, xmax = 0, ymax = 0;
    uint8_t w, h, span, margin, cell, side;
    int16_t left, top, sx, sy;
    uint16_t count, area;

    for(i = 0; i < IMG_PIXELS; i++) out[i] = 0;

    for(y = 0; y < INK_SIZE; y++)
        for(x = 0; x < INK_SIZE; x++)
            if(Ink_Get(x, y))
            {
                if(x < xmin) xmin = x;
                if(x > xmax) xmax = x;
                if(y < ymin) ymin = y;
                if(y > ymax) ymax = y;
            }
    if(xmin == 64) return 0;

    w = xmax - xmin + 1;
    h = ymax - ymin + 1;
    span = (w > h) ? w : h;
    margin = 0;
    if(divisor != 0)
        margin = (span + divisor - 1u) / divisor;
    cell = (span + 2u * margin + 7u) / 8u;
    side = cell * 8u;
    left = (int16_t)xmin - (side - w) / 2;
    top = (int16_t)ymin - (side - h) / 2;
    area = (uint16_t)cell * cell;

    for(y = 0; y < IMG_SIZE; y++)
        for(x = 0; x < IMG_SIZE; x++)
        {
            count = 0;
            for(v = 0; v < cell; v++)
                for(u = 0; u < cell; u++)
                {
                    sx = left + (int16_t)x * cell + u;
                    sy = top + (int16_t)y * cell + v;
                    if(sx >= 0 && sx < INK_SIZE && sy >= 0 && sy < INK_SIZE)
                        count += Ink_Get((uint8_t)sx, (uint8_t)sy);
                }
            j = y * IMG_SIZE + x;
            out[j] = (uint8_t)((count * 16u + area / 2u) / area);
        }
    return 1;
}

#define BRUSH_RADIUS 2

typedef struct {
    uint8_t nonempty;
    uint8_t best_digit;
    uint8_t best_mode;       /* 0: divisor=8, 1: divisor=16, 2: divisor=0 */
    uint8_t _pad;
    int32_t best_gap;
    uint8_t mode_digits[3];
    uint8_t _pad2;
    int32_t mode_gaps[3];
    int32_t mode_scores[3][10];
    uint8_t mode_imgs_raw[3][64]; /* output of Img_PrepareMargin before Rotate_Image */
    uint8_t mode_imgs[3][64];     /* input to MLP_Scores (after Rotate_Image if enabled) */
    uint8_t best_img[64];
} PicPredictResult;

/* Exact copy of Rotate_Image() from firmware/main.c */
static void rotate_image_180(uint8_t img[64])
{
    uint8_t i, temp;
    for (i = 0; i < 32; i++) {
        temp = img[i];
        img[i] = img[63 - i];
        img[63 - i] = temp;
    }
}

/* Exact copy of Score_Gap() from firmware/main.c */
static int32_t score_gap(const int32_t scores[10], uint8_t best)
{
    uint8_t i, second = (best == 0) ? 1 : 0;
    for (i = 0; i < 10; i++) {
        if (i != best && scores[i] > scores[second]) {
            second = i;
        }
    }
    return scores[best] - scores[second];
}

void pic_ink_clear(void)
{
    Ink_Clear();
}

void pic_ink_rect(int16_t x0, int16_t y0, int16_t x1, int16_t y1)
{
    Ink_Rect(x0, y0, x1, y1);
}

/* Exact copy of LCD_DrawPoint()'s ink update from firmware/main.c */
void pic_draw_point(int16_t x, int16_t y)
{
    int16_t x0 = x - BRUSH_RADIUS;
    int16_t x1 = x + BRUSH_RADIUS;
    int16_t y0 = y - BRUSH_RADIUS;
    int16_t y1 = y + BRUSH_RADIUS;
    Ink_Rect(x0, y0, x1, y1);
}

/* Exact copy of LCD_DrawLine() Bresenham ink update from firmware/main.c */
void pic_draw_line(int16_t x0, int16_t y0, int16_t x1, int16_t y1)
{
    int16_t dx, dy, sx, sy, err, e2;
    uint8_t step = 0;

    dx = x1 - x0;
    if (dx < 0) dx = -dx;
    dy = y1 - y0;
    if (dy < 0) dy = -dy;
    dy = -dy;

    sx = (x0 < x1) ? 1 : -1;
    sy = (y0 < y1) ? 1 : -1;
    err = dx + dy;

    while (1) {
        if (step == 0)
            pic_draw_point(x0, y0);

        if (x0 == x1 && y0 == y1) {
            if (step != 0)
                pic_draw_point(x0, y0);
            break;
        }

        e2 = 2 * err;
        if (e2 >= dy) {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            y0 += sy;
        }

        step++;
        if (step >= 3)
            step = 0;
    }
}

void pic_set_ink_bytes(const uint8_t src[INK_BYTES])
{
    memcpy(ink, src, INK_BYTES);
}

void pic_get_ink_bytes(uint8_t dst[INK_BYTES])
{
    memcpy(dst, ink, INK_BYTES);
}

void pic_set_ink_grid(const uint8_t grid[INK_SIZE * INK_SIZE])
{
    uint8_t x, y;
    Ink_Clear();
    for (y = 0; y < INK_SIZE; y++) {
        for (x = 0; x < INK_SIZE; x++) {
            if (grid[(uint16_t)y * INK_SIZE + x]) {
                ink[(uint16_t)y * 8u + (x >> 3)] |= (uint8_t)(1u << (x & 7u));
            }
        }
    }
}

void pic_get_ink_grid(uint8_t grid[INK_SIZE * INK_SIZE])
{
    uint8_t x, y;
    for (y = 0; y < INK_SIZE; y++) {
        for (x = 0; x < INK_SIZE; x++) {
            grid[(uint16_t)y * INK_SIZE + x] = Ink_Get(x, y);
        }
    }
}

uint8_t pic_img_prepare_margin(uint8_t out[IMG_PIXELS], uint8_t divisor)
{
    return Baseline_Img_PrepareMargin(out, divisor);
}

uint8_t pic_mlp_scores(const uint8_t img[IMG_PIXELS], int32_t scores[10])
{
    return MLP_Scores(img, scores);
}

int32_t pic_score_gap(const int32_t scores[10], uint8_t best)
{
    return score_gap(scores, best);
}

/* Exact mirror of Predict_Task() in firmware/main.c (with optional rotate180 toggle). */
void pic_predict_current_ink(uint8_t apply_rotate180, PicPredictResult *res)
{
    uint8_t mode, divisor, digit, best_mode = 0, best_digit = 0;
    int32_t gap, best_gap = 0;
    uint8_t img[IMG_PIXELS];
    int32_t scores[10];

    memset(res, 0, sizeof(*res));

    for (mode = 0; mode < 3; mode++) {
        divisor = (mode == 0) ? 8 : ((mode == 1) ? 16 : 0);
        if (!Baseline_Img_PrepareMargin(img, divisor)) {
            res->nonempty = 0;
            return;
        }
        memcpy(res->mode_imgs_raw[mode], img, IMG_PIXELS);
        if (apply_rotate180) {
            rotate_image_180(img);
        }
        memcpy(res->mode_imgs[mode], img, IMG_PIXELS);

        digit = MLP_Scores(img, scores);
        gap = score_gap(scores, digit);

        res->mode_digits[mode] = digit;
        res->mode_gaps[mode] = gap;
        memcpy(res->mode_scores[mode], scores, sizeof(scores));

        if (mode == 0 || gap > best_gap) {
            best_gap = gap;
            best_mode = mode;
            best_digit = digit;
        }
    }

    res->nonempty = 1;
    res->best_mode = best_mode;
    res->best_digit = best_digit;
    res->best_gap = best_gap;
    memcpy(res->best_img, res->mode_imgs[best_mode], IMG_PIXELS);
}

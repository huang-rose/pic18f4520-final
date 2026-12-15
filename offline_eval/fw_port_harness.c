/*
 * fw_port_harness.c - Host verification harness compiling the ACTUAL modified
 * firmware/ink_map.c, firmware/img_prep.c, and firmware/mlp_run.c verbatim,
 * paired with the exact Predict_Task() multi-scale fusion logic from firmware/main.c.
 *
 * Build (macOS):
 *   cc -O2 -Wall -Wextra -Werror -shared -fPIC -I../firmware \
 *      fw_port_harness.c ../firmware/img_prep.c ../firmware/mlp_run.c -o libfw_port.dylib
 */

#include <stdint.h>
#include <string.h>

#include "../firmware/ink_map.c"
#include "img_prep.h"
#include "mlp_run.h"

typedef struct {
    uint8_t nonempty;
    uint8_t best_mode;
    uint8_t best_digit;
    uint8_t dedup_skips;
    uint8_t rebuild_skipped;
    uint8_t _pad[3];
    uint8_t mode_digits[3];
    uint8_t _pad2;
    int32_t mode_gaps[3];
    int32_t mode_scores[3][10];
    uint8_t mode_imgs[3][64];
    uint8_t best_img[64];
} FwPortResult;

static const uint8_t MARGIN_NUM32[3] = { 4u, 3u, 2u };

static void rotate_image(uint8_t img[64])
{
    uint8_t i, temp;
    for(i = 0; i < 32; i++)
    {
        temp = img[i];
        img[i] = img[63 - i];
        img[63 - i] = temp;
    }
}

static int32_t score_gap(const int32_t scores[10], uint8_t best)
{
    uint8_t i, second = (best == 0) ? 1 : 0;
    for(i = 0; i < 10; i++)
        if(i != best && scores[i] > scores[second]) second = i;
    return scores[best] - scores[second];
}

void fw_set_ink_bytes(const uint8_t src[INK_BYTES])
{
    memcpy(ink, src, INK_BYTES);
}

void fw_predict(FwPortResult *res)
{
    Img_BBox bbox;
    uint8_t mode, digit = 0, c, best_mode = 0, best_digit = 0;
    uint8_t side, prev_side = 0, best_side = 0;
    int32_t gap = 0, best_gap = 0, w;
    uint8_t img[IMG_PIXELS];
    int32_t scores[10];
    int32_t fused_scores[10];

    memset(res, 0, sizeof(*res));

    if(!Img_FindBBox(&bbox))
    {
        res->nonempty = 0;
        return;
    }

    for(c = 0; c < 10; c++) fused_scores[c] = 0;

    for(mode = 0; mode < 3; mode++)
    {
        side = Img_CalcSide(&bbox, MARGIN_NUM32[mode]);
        if(mode == 0u || side != prev_side)
        {
            Img_ResampleExactBBox(img, &bbox, MARGIN_NUM32[mode]);
            Img_SmoothGain5Tap(img);
            rotate_image(img);
            digit = MLP_Scores(img, scores);
            gap = score_gap(scores, digit);
            prev_side = side;
        }
        else
        {
            res->dedup_skips++;
        }

        res->mode_digits[mode] = digit;
        res->mode_gaps[mode] = gap;
        memcpy(res->mode_scores[mode], scores, sizeof(scores));
        memcpy(res->mode_imgs[mode], img, IMG_PIXELS);

        if(mode == 0u || gap > best_gap)
        {
            best_gap = gap;
            best_mode = mode;
            best_side = side;
        }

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

    if(best_side != prev_side)
    {
        Img_ResampleExactBBox(img, &bbox, MARGIN_NUM32[best_mode]);
        Img_SmoothGain5Tap(img);
        rotate_image(img);
        res->rebuild_skipped = 0;
    }
    else
    {
        res->rebuild_skipped = 1;
    }

    res->nonempty = 1;
    res->best_mode = best_mode;
    res->best_digit = best_digit;
    memcpy(res->best_img, img, IMG_PIXELS);
}

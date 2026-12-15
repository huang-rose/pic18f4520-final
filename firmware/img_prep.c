#include "img_prep.h"
#include "ink_map.h"

uint8_t Img_FindBBox(Img_BBox *bbox)
{
    uint8_t x, y;
    uint8_t xmin = INK_SIZE, ymin = INK_SIZE, xmax = 0, ymax = 0;

    for(y = 0; y < INK_SIZE; y++)
    {
        for(x = 0; x < INK_SIZE; x++)
        {
            if(Ink_Get(x, y))
            {
                if(x < xmin) xmin = x;
                if(x > xmax) xmax = x;
                if(y < ymin) ymin = y;
                if(y > ymax) ymax = y;
            }
        }
    }

    if(xmin == INK_SIZE) return 0;
    bbox->xmin = xmin;
    bbox->ymin = ymin;
    bbox->xmax = xmax;
    bbox->ymax = ymax;
    return 1;
}

void Img_ResampleExactBBox(uint8_t out[IMG_PIXELS],
                           const Img_BBox *bbox,
                           uint8_t margin_num32)
{
    uint8_t gx, gy, w, h, span, margin, side;
    int16_t left8, top8;
    int16_t x0_8, x1_8, y0_8, y1_8;
    int16_t sx_start, sx_end, sy_start, sy_end, sx, sy;
    int16_t a, b;
    uint8_t ox, oy;
    uint16_t area, half_area, acc;
    uint32_t val;

    w = bbox->xmax - bbox->xmin + 1u;
    h = bbox->ymax - bbox->ymin + 1u;
    span = (w > h) ? w : h;

    margin = 0u;
    if(margin_num32 != 0u)
        margin = (uint8_t)(((uint16_t)span * (uint16_t)margin_num32 + 31u) >> 5);

    side = span + (uint8_t)(margin << 1);

    // Center the square crop window in 8x sub-pixel coordinates.
    left8 = (int16_t)(4 * ((int16_t)bbox->xmin + (int16_t)bbox->xmax + 1) - 4 * (int16_t)side);
    top8  = (int16_t)(4 * ((int16_t)bbox->ymin + (int16_t)bbox->ymax + 1) - 4 * (int16_t)side);

    area = (uint16_t)side * (uint16_t)side;
    half_area = area >> 1;

    // Exact fractional area integration per 8x8 cell; outside bitmap is 0.
    for(gy = 0; gy < IMG_SIZE; gy++)
    {
        y0_8 = top8 + (int16_t)gy * (int16_t)side;
        y1_8 = y0_8 + (int16_t)side;
        sy_start = (y0_8 <= 0) ? 0 : (y0_8 >> 3);
        sy_end = (y1_8 <= 0) ? -1 : ((y1_8 - 1) >> 3);
        if(sy_end >= INK_SIZE) sy_end = INK_SIZE - 1;

        for(gx = 0; gx < IMG_SIZE; gx++)
        {
            x0_8 = left8 + (int16_t)gx * (int16_t)side;
            x1_8 = x0_8 + (int16_t)side;
            sx_start = (x0_8 <= 0) ? 0 : (x0_8 >> 3);
            sx_end = (x1_8 <= 0) ? -1 : ((x1_8 - 1) >> 3);
            if(sx_end >= INK_SIZE) sx_end = INK_SIZE - 1;

            acc = 0u;
            for(sy = sy_start; sy <= sy_end; sy++)
            {
                a = sy << 3;
                if(a < y0_8) a = y0_8;
                b = (sy + 1) << 3;
                if(b > y1_8) b = y1_8;
                if(b <= a) continue;
                oy = (uint8_t)(b - a);

                for(sx = sx_start; sx <= sx_end; sx++)
                {
                    if(Ink_Get((uint8_t)sx, (uint8_t)sy))
                    {
                        a = sx << 3;
                        if(a < x0_8) a = x0_8;
                        b = (sx + 1) << 3;
                        if(b > x1_8) b = x1_8;
                        if(b > a)
                        {
                            ox = (uint8_t)(b - a);
                            acc += (uint8_t)(ox * oy);
                        }
                    }
                }
            }

            val = ((uint32_t)acc * 16UL + (uint32_t)half_area) / (uint32_t)area;
            out[(uint8_t)(gy * IMG_SIZE + gx)] = (val > 16UL) ? 16u : (uint8_t)val;
        }
    }
}

void Img_SmoothGain5Tap(uint8_t img[IMG_PIXELS])
{
    uint8_t tmp[IMG_PIXELS];
    uint8_t gy, gx, idx, s;

    for(idx = 0; idx < IMG_PIXELS; idx++)
        tmp[idx] = img[idx];

    for(gy = 0; gy < IMG_SIZE; gy++)
    {
        for(gx = 0; gx < IMG_SIZE; gx++)
        {
            idx = (uint8_t)(gy * IMG_SIZE + gx);
            s = (uint8_t)((tmp[idx] << 2) + 2u);
            if(gy > 0u) s += tmp[idx - 8u];
            if(gy < 7u) s += tmp[idx + 8u];
            if(gx > 0u) s += tmp[idx - 1u];
            if(gx < 7u) s += tmp[idx + 1u];
            s >>= 2;
            img[idx] = (s > 16u) ? 16u : s;
        }
    }
}

uint8_t Img_PrepareExactSmooth(uint8_t out[IMG_PIXELS], uint8_t margin_num32)
{
    Img_BBox bbox;
    uint8_t i;

    if(!Img_FindBBox(&bbox))
    {
        for(i = 0; i < IMG_PIXELS; i++) out[i] = 0u;
        return 0;
    }

    Img_ResampleExactBBox(out, &bbox, margin_num32);
    Img_SmoothGain5Tap(out);
    return 1;
}

uint8_t Img_Prepare(uint8_t out[IMG_PIXELS])
{
    return Img_PrepareExactSmooth(out, 3u);
}

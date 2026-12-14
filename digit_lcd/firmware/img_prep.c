#include "img_prep.h"
#include "ink_map.h"

uint8_t Img_PrepareMargin(uint8_t out[IMG_PIXELS], uint8_t divisor)
{
    uint8_t x, y, i, j, u, v;
    uint8_t xmin = 64, ymin = 64, xmax = 0, ymax = 0;
    uint8_t w, h, span, margin, cell, side;
    int16_t left, top, sx, sy;
    uint16_t count, area;

    for(i = 0; i < IMG_PIXELS; i++) out[i] = 0;

    // 1. Find bounding box.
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

    // 2. Square crop with margin, rounded up to 8 equal cells.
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

    // 3. Average ink coverage per cell; outside bitmap is white.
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

uint8_t Img_Prepare(uint8_t out[IMG_PIXELS])
{
    return Img_PrepareMargin(out, 8);
}

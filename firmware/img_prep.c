#include "img_prep.h"
#include "ink_map.h"

uint8_t Img_FindBBox(Img_BBox *bbox)
{
    const uint8_t *raw = Ink_Raw();
    uint8_t y, bx, b, x;
    uint8_t xmin = INK_SIZE, ymin = INK_SIZE, xmax = 0, ymax = 0;

    for(y = 0; y < INK_SIZE; y++)
    {
        const uint8_t *row = raw + ((uint16_t)y << 3);
        for(bx = 0; bx < 8u; bx++)
        {
            b = row[bx];
            if(b == 0u) continue;
            if(y < ymin) ymin = y;
            ymax = y;
            x = (uint8_t)(bx << 3);
            while(b != 0u)
            {
                if(b & 1u)
                {
                    if(x < xmin) xmin = x;
                    if(x > xmax) xmax = x;
                }
                b >>= 1;
                x++;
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

uint8_t Img_CalcSide(const Img_BBox *bbox, uint8_t margin_num32)
{
    uint8_t w, h, span, margin;
    w = bbox->xmax - bbox->xmin + 1u;
    h = bbox->ymax - bbox->ymin + 1u;
    span = (w > h) ? w : h;
    margin = 0u;
    if(margin_num32 != 0u)
        margin = (uint8_t)(((uint16_t)span * (uint16_t)margin_num32 + 31u) >> 5);
    return (uint8_t)(span + (uint8_t)(margin << 1));
}

void Img_ResampleExactBBox(uint8_t out[IMG_PIXELS],
                           const Img_BBox *bbox,
                           uint8_t margin_num32)
{
    const uint8_t *raw = Ink_Raw();
    uint8_t gx, gy, side;
    int16_t left8, top8;
    int16_t x0_8, x1_8, y0_8, y1_8;
    int16_t sx_start_i, sx_end_i, sy_start_i, sy_end_i;
    uint8_t sx_start, sx_end, sy_start, sy_end;
    uint8_t oy_first, oy_last, ox_first, ox_last;
    uint8_t sy, oy, bx, bx_start, bx_end, b, x0_b, lo, hi, sx, row_ox, q, bit;
    uint16_t area, acc, rem;

    side = Img_CalcSide(bbox, margin_num32);

    // Center the square crop window in 8x sub-pixel coordinates.
    left8 = (int16_t)(4 * ((int16_t)bbox->xmin + (int16_t)bbox->xmax + 1) - 4 * (int16_t)side);
    top8  = (int16_t)(4 * ((int16_t)bbox->ymin + (int16_t)bbox->ymax + 1) - 4 * (int16_t)side);

    area = (uint16_t)side * (uint16_t)side;

    // Exact fractional area integration per 8x8 cell; outside bitmap is 0.
    // Zero Ink_Get calls, zero software divisions, zero uint32_t math.
    for(gy = 0u; gy < IMG_SIZE; gy++)
    {
        y0_8 = top8 + (int16_t)gy * (int16_t)side;
        y1_8 = y0_8 + (int16_t)side;
        sy_start_i = (y0_8 <= 0) ? 0 : (y0_8 >> 3);
        sy_end_i   = (y1_8 <= 0) ? -1 : ((y1_8 - 1) >> 3);
        if(sy_end_i >= INK_SIZE) sy_end_i = INK_SIZE - 1;

        if(sy_start_i > sy_end_i)
        {
            for(gx = 0u; gx < IMG_SIZE; gx++)
                out[(uint8_t)((gy << 3) | gx)] = 0u;
            continue;
        }

        sy_start = (uint8_t)sy_start_i;
        sy_end   = (uint8_t)sy_end_i;

        // Precompute vertical edge overlaps; all interior rows have oy == 8.
        {
            int16_t a0 = (int16_t)sy_start << 3;
            int16_t b0 = (int16_t)(sy_start + 1u) << 3;
            if(a0 < y0_8) a0 = y0_8;
            if(b0 > y1_8) b0 = y1_8;
            oy_first = (uint8_t)(b0 - a0);

            if(sy_end > sy_start)
            {
                int16_t b1 = (int16_t)(sy_end + 1u) << 3;
                if(b1 > y1_8) b1 = y1_8;
                oy_last = (uint8_t)(b1 - ((int16_t)sy_end << 3));
            }
            else
            {
                oy_last = oy_first;
            }
        }

        for(gx = 0u; gx < IMG_SIZE; gx++)
        {
            x0_8 = left8 + (int16_t)gx * (int16_t)side;
            x1_8 = x0_8 + (int16_t)side;
            sx_start_i = (x0_8 <= 0) ? 0 : (x0_8 >> 3);
            sx_end_i   = (x1_8 <= 0) ? -1 : ((x1_8 - 1) >> 3);
            if(sx_end_i >= INK_SIZE) sx_end_i = INK_SIZE - 1;

            if(sx_start_i > sx_end_i)
            {
                out[(uint8_t)((gy << 3) | gx)] = 0u;
                continue;
            }

            sx_start = (uint8_t)sx_start_i;
            sx_end   = (uint8_t)sx_end_i;

            // Precompute horizontal edge overlaps; all interior columns have ox == 8.
            {
                int16_t a0 = (int16_t)sx_start << 3;
                int16_t b0 = (int16_t)(sx_start + 1u) << 3;
                if(a0 < x0_8) a0 = x0_8;
                if(b0 > x1_8) b0 = x1_8;
                ox_first = (uint8_t)(b0 - a0);

                if(sx_end > sx_start)
                {
                    int16_t b1 = (int16_t)(sx_end + 1u) << 3;
                    if(b1 > x1_8) b1 = x1_8;
                    ox_last = (uint8_t)(b1 - ((int16_t)sx_end << 3));
                }
                else
                {
                    ox_last = ox_first;
                }
            }

            bx_start = (uint8_t)(sx_start >> 3);
            bx_end   = (uint8_t)(sx_end >> 3);
            acc = 0u;

            for(sy = sy_start; sy <= sy_end; sy++)
            {
                const uint8_t *row = raw + ((uint16_t)sy << 3);
                row_ox = 0u;

                for(bx = bx_start; bx <= bx_end; bx++)
                {
                    b = row[bx];
                    if(b == 0u) continue;

                    x0_b = (uint8_t)(bx << 3);
                    lo = (x0_b < sx_start) ? sx_start : x0_b;
                    hi = (uint8_t)(x0_b + 7u);
                    if(hi > sx_end) hi = sx_end;

                    b >>= (lo & 7u);
                    for(sx = lo; sx <= hi && b != 0u; sx++, b >>= 1)
                    {
                        if(b & 1u)
                        {
                            if(sx == sx_start) row_ox += ox_first;
                            else if(sx == sx_end) row_ox += ox_last;
                            else row_ox += 8u;
                        }
                    }
                }

                if(row_ox != 0u)
                {
                    if(sy == sy_start) oy = oy_first;
                    else if(sy == sy_end) oy = oy_last;
                    else oy = 8u;
                    acc += (uint16_t)row_ox * (uint16_t)oy;
                }
            }

            // Bit-exact 5-bit restoring division in uint16_t:
            // equals ((uint32_t)acc * 16UL + (area >> 1)) / area for all side in 1..80.
            q = 0u;
            if(acc != 0u)
            {
                if(acc >= area)
                {
                    q = 16u;
                }
                else
                {
                    rem = acc;
                    for(bit = 0u; bit < 5u; bit++)
                    {
                        rem <<= 1;
                        q <<= 1;
                        if(rem >= area)
                        {
                            rem -= area;
                            q |= 1u;
                        }
                    }
                    q = (uint8_t)((q + 1u) >> 1);
                }
            }
            out[(uint8_t)((gy << 3) | gx)] = q;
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

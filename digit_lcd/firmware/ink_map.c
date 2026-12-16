#include "ink_map.h"
#include <string.h>

// 64 x 64, 1 bit/pixel
static uint8_t ink[INK_BYTES];

void Ink_Clear(void)
{
    memset(ink, 0, sizeof(ink));
}

uint8_t Ink_Get(uint8_t x, uint8_t y)
{
    if(x >= INK_SIZE || y >= INK_SIZE) return 0;
    return (ink[(uint16_t)y * 8u + (x >> 3)] >> (x & 7u)) & 1u;
}

const uint8_t *Ink_Raw(void)
{
    return ink;
}

// LCD 240x320 -> virtual 320x320 -> 64x64
// Horizontal padding = 40 LCD pixels on each side.
void Ink_Rect(int16_t x0, int16_t y0, int16_t x1, int16_t y1)
{
    uint8_t x, y, bx0, bx1, by0, by1;
    if(x0 > x1 || y0 > y1 || x1 < 0 || y1 < 0 || x0 >= 240 || y0 >= 320) return;
    if(x0 < 0) x0 = 0;
    if(y0 < 0) y0 = 0;
    if(x1 > 239) x1 = 239;
    if(y1 > 319) y1 = 319;
    bx0 = (uint8_t)((x0 + 40) / 5);
    bx1 = (uint8_t)((x1 + 40) / 5);
    by0 = (uint8_t)(y0 / 5);
    by1 = (uint8_t)(y1 / 5);
    for(y = by0; y <= by1; y++)
        for(x = bx0; x <= bx1; x++)
            ink[(uint16_t)y * 8u + (x >> 3)] |= (uint8_t)(1u << (x & 7u));
}


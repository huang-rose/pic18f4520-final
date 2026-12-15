#ifndef INK_MAP_H
#define INK_MAP_H
#include <stdint.h>
#define INK_SIZE 64
#define INK_BYTES 512
void Ink_Clear(void);
void Ink_Rect(int16_t x0, int16_t y0, int16_t x1, int16_t y1);
uint8_t Ink_Get(uint8_t x, uint8_t y);
// Read-only pointer to the packed 64x64 (512-byte) bitmap, 8 bytes/row LSB-first.
const uint8_t *Ink_Raw(void);
#endif

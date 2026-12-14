#ifndef IMG_PREP_H
#define IMG_PREP_H
#include <stdint.h>
#define IMG_SIZE 8
#define IMG_PIXELS 64
// Returns 1 for nonempty ink, 0 for empty. Row-major output, 0..16.
uint8_t Img_Prepare(uint8_t out[IMG_PIXELS]);
// divisor: 8, 16, or 0 (no added margin).
uint8_t Img_PrepareMargin(uint8_t out[IMG_PIXELS], uint8_t divisor);
#endif

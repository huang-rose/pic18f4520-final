#ifndef IMG_PREP_H
#define IMG_PREP_H
#include <stdint.h>

#define IMG_SIZE 8
#define IMG_PIXELS 64

// Bounding box of active ink pixels inside the 64x64 bitmap.
typedef struct {
    uint8_t xmin;
    uint8_t ymin;
    uint8_t xmax;
    uint8_t ymax;
} Img_BBox;

// Scans the 64x64 bitmap once (byte-skipping zero words). Returns 1 if nonempty.
uint8_t Img_FindBBox(Img_BBox *bbox);

// Returns the square crop side length (span + 2*margin) for a given margin_num32.
uint8_t Img_CalcSide(const Img_BBox *bbox, uint8_t margin_num32);

// Exact 8x sub-pixel fractional area resampling into 8x8 grayscale (0..16).
// margin_num32: numerator over 32 (e.g. 2 -> 1/16, 3 -> 3/32, 4 -> 1/8, 0 -> 0).
void Img_ResampleExactBBox(uint8_t out[IMG_PIXELS],
                           const Img_BBox *bbox,
                           uint8_t margin_num32);

// 5-tap bit-shift anti-aliasing + 2x gain filter in-place:
//   out[y][x] = clamp16((4*c + u + d + l + r + 2) >> 2)
void Img_SmoothGain5Tap(uint8_t img[IMG_PIXELS]);

// Convenience wrapper: FindBBox + ResampleExactBBox + SmoothGain5Tap.
// Returns 1 for nonempty ink, 0 for empty. Row-major output, 0..16.
uint8_t Img_PrepareExactSmooth(uint8_t out[IMG_PIXELS], uint8_t margin_num32);

// Default single-scale preparation (margin = 3/32).
uint8_t Img_Prepare(uint8_t out[IMG_PIXELS]);

// Division-free 16x sub-pixel fractional area resampling into packed 16x16 2-bit
// image (64 bytes, 4 pixels/byte LSB-first, intensity 0..3 with 6x thin-stroke gain).
// If rotate180 != 0, outputs rotated 180 degrees to match physical LCD orientation.
void Img_Resample16x16_2bit(uint8_t bmp16[64],
                            const Img_BBox *bbox,
                            uint8_t margin_num32,
                            uint8_t rotate180);

#endif

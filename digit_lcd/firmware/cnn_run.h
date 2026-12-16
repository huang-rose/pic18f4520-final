#ifndef CNN_RUN_H
#define CNN_RUN_H
#include <stdint.h>
#include "img_prep.h"

// Run 2-Layer LeNet-Tiny INT8 CNN (16x16 2-bit -> Conv1 1->8 + Pool -> Conv2 8->24 + Pool -> FC10)
// on packed 64-byte bitmap, writing digit logits 0..9 to scores[10] and returning argmax digit.
uint8_t CNN_Scores(const uint8_t bmp16[64], const Img_BBox *bbox, int32_t scores[10]);

#endif

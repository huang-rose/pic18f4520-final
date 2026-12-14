#ifndef MLP_RUN_H
#define MLP_RUN_H
#include <stdint.h>
// Input: 64 row-major grayscale values, 0..16.
// Return: predicted digit, 0..9.
uint8_t MLP_Predict(const uint8_t img[64]);
// Raw output scores, indexed by digit.
uint8_t MLP_Scores(const uint8_t img[64], int32_t scores[10]);
#endif

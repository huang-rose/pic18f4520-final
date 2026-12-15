#include "mlp_run.h"
#include "weights.h"

#if IN_DIM != 64 || HID_DIM != 16 || OUT_DIM != 10
#error Unexpected MLP dimensions
#endif

// Proven safe for current weights.h: worst-case Layer-1 sum in [-18912, +22832]
// fits in int16_t ([-32768, 32767]). Set to 0 if retrained weights exceed int16_t.
#define MLP_L1_ACC_INT16 1

uint8_t MLP_Scores(const uint8_t img[64], int32_t scores[10])
{
    uint8_t h, i, k, o, best = 0;
    uint8_t nz_idx[IN_DIM];
    uint8_t nz_cnt = 0;
    uint8_t act_idx[HID_DIM];
    int8_t  act_val[HID_DIM];
    uint8_t act_cnt = 0;
    int32_t acc32, best_score = 0;

    // Pre-collect non-zero input indices once (skips ~36% of Layer-1 MACs).
    for(i = 0; i < IN_DIM; i++)
    {
        if(img[i] != 0u)
            nz_idx[nz_cnt++] = i;
    }

    // Layer 1: sparse input -> hidden; ReLU and quantization.
    // Signed 8x8 -> 16 multiply avoids 32x32 ___lmul on PIC18F4520.
    for(h = 0; h < HID_DIM; h++)
    {
        const int8_t *wrow = W1[h];
#if MLP_L1_ACC_INT16
        int16_t acc16 = (int16_t)B1[h] * 16;
        for(k = 0; k < nz_cnt; k++)
        {
            i = nz_idx[k];
            acc16 += (int16_t)((int8_t)img[i]) * (int16_t)wrow[i];
        }
        if(acc16 > 0)
        {
            acc16 >>= L1_SHIFT;
            if(acc16 > 127) acc16 = 127;
            if(acc16 > 0)
            {
                act_idx[act_cnt] = h;
                act_val[act_cnt] = (int8_t)acc16;
                act_cnt++;
            }
        }
#else
        acc32 = (int32_t)B1[h] * 16;
        for(k = 0; k < nz_cnt; k++)
        {
            i = nz_idx[k];
            acc32 += (int16_t)((int8_t)img[i]) * (int16_t)wrow[i];
        }
        if(acc32 > 0)
        {
            acc32 >>= L1_SHIFT;
            if(acc32 > 127) acc32 = 127;
            if(acc32 > 0)
            {
                act_idx[act_cnt] = h;
                act_val[act_cnt] = (int8_t)acc32;
                act_cnt++;
            }
        }
#endif
    }

    // Layer 2: active hidden -> output; argmax without softmax.
    // Automatically skips dead neurons (h=8, 10) and ReLU-zeroed units.
    for(o = 0; o < OUT_DIM; o++)
    {
        const int8_t *wrow = W2[o];
        acc32 = B2[o];
        for(k = 0; k < act_cnt; k++)
        {
            acc32 += (int16_t)act_val[k] * (int16_t)wrow[act_idx[k]];
        }

        if(scores != 0) scores[o] = acc32;

        if(o == 0 || acc32 > best_score)
        {
            best_score = acc32;
            best = o;
        }
    }
    return best;
}

uint8_t MLP_Predict(const uint8_t img[64])
{
    return MLP_Scores(img, 0);
}

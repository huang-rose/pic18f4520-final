#include "mlp_run.h"
#include "weights.h"

#if IN_DIM != 64 || HID_DIM != 16 || OUT_DIM != 10
#error Unexpected MLP dimensions
#endif

uint8_t MLP_Scores(const uint8_t img[64], int32_t scores[10])
{
    uint8_t h, i, o, best = 0;
    int8_t hidden[HID_DIM];
    int32_t acc, best_score = 0;

    // Layer 1: input -> hidden; ReLU and quantization.
    for(h = 0; h < HID_DIM; h++)
    {
        acc = (int32_t)B1[h] * 16;
        for(i = 0; i < IN_DIM; i++)
            acc += (int32_t)img[i] * W1[h][i];

        if(acc < 0) acc = 0;
        acc >>= L1_SHIFT;
        if(acc > 127) acc = 127;
        hidden[h] = (int8_t)acc;
    }

    // Layer 2: hidden -> output; argmax without softmax.
    for(o = 0; o < OUT_DIM; o++)
    {
        acc = (int32_t)B2[o];
        for(h = 0; h < HID_DIM; h++)
            acc += (int32_t)hidden[h] * W2[o][h];

        if(scores != 0) scores[o] = acc;

        if(o == 0 || acc > best_score)
        {
            best_score = acc;
            best = o;
        }
    }
    return best;
}

uint8_t MLP_Predict(const uint8_t img[64])
{
    return MLP_Scores(img, 0);
}

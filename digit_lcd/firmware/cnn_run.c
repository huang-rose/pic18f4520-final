#include "cnn_run.h"
#include "calc_model.h"

#ifdef __XC8
typedef __int24 cnn_acc_t;
#else
typedef int32_t cnn_acc_t;
#endif

// Streaming 4-row Pool1 ring buffer (4 x 7 x 4 = 112B each + 4B nz mask = 228B total)
// instead of full 7-row buffer (399B), saving 171B static RAM for PIC18F4520.
static uint8_t p1_a[112];
static uint8_t p1_b[112];
static uint8_t p1_nz[4];

static uint8_t cnn_bmp_get(const uint8_t bmp16[64], uint8_t u, uint8_t v)
{
    uint8_t idx = (uint8_t)((v << 2) | (u >> 2));
    return (uint8_t)((bmp16[idx] >> ((u & 3u) << 1)) & 3u);
}

static void compute_pool1_row(const uint8_t bmp16[64], uint8_t py)
{
    uint8_t slot = (uint8_t)(py & 3u);
    uint8_t row_mask = 0u;
    uint8_t px, ch, dy, dx, ky, kx;

    for(px = 0u; px < 7u; px++)
    {
        uint8_t pbase = (uint8_t)(((slot * 7u) + px) << 2);
        uint8_t any_nz = 0u;
        for(ch = 0u; ch < CALC_C1_OUT; ch++)
        {
            uint8_t best = 0u;
            for(dy = 0u; dy < 2u; dy++)
            {
                uint8_t oy = (uint8_t)((py << 1) + dy);
                for(dx = 0u; dx < 2u; dx++)
                {
                    uint8_t ox = (uint8_t)((px << 1) + dx);
                    int16_t acc = C1_B[ch];
                    uint8_t wi = 0u;
                    for(ky = 0u; ky < 3u; ky++)
                    {
                        uint8_t vy = (uint8_t)(oy + ky);
                        for(kx = 0u; kx < 3u; kx++, wi++)
                        {
                            uint8_t pv = cnn_bmp_get(bmp16, (uint8_t)(ox + kx), vy);
                            if(pv != 0u)
                            {
                                int16_t w = (int16_t)C1_W[wi][ch];
                                if(pv == 1u) acc += w;
                                else if(pv == 2u) acc += (w << 1);
                                else acc += w + (w << 1);
                            }
                        }
                    }
                    {
                        int16_t q = acc >> 4;
                        if(q > 127) q = 127;
                        if(q > (int16_t)best) best = (uint8_t)q;
                    }
                }
            }
            if(best != 0u) any_nz = 1u;
            if(ch < 4u) p1_a[pbase + ch] = best;
            else        p1_b[pbase + (ch - 4u)] = best;
        }
        if(any_nz != 0u) row_mask |= (uint8_t)(1u << px);
    }
    p1_nz[slot] = row_mask;
}

uint8_t CNN_Scores(const uint8_t bmp16[64], const Img_BBox *bbox, int32_t scores[10])
{
    uint8_t py, px, ch2, dy, dx, c, k;
    uint8_t p1_computed = 0u;
    uint8_t fidx = 0u, best_c = 0u;
    uint8_t bw, bh;
    uint8_t topo[4];
    int32_t best_sc;

    // Initialize output digit logits 0..9 directly (no duplicate stack array)
    for(c = 0u; c < 10u; c++) scores[c] = (int32_t)FC_B[c];

    // Stage 1+2 fused: compute only needed Pool1 rows (up to py*2+2) -> Conv2 + MaxPool -> FC[0..9]
    for(py = 0u; py < 3u; py++)
    {
        uint8_t need = (uint8_t)(((uint8_t)(py << 1)) + 3u);
        if(need > 7u) need = 7u;
        while(p1_computed < need)
        {
            compute_pool1_row(bmp16, p1_computed);
            p1_computed++;
        }

        for(px = 0u; px < 3u; px++)
        {
            for(ch2 = 0u; ch2 < CALC_C2_OUT; ch2++, fidx++)
            {
                const int8_t *w_ch = C2_W_T[ch2];
                uint8_t best = 0u;
                for(dy = 0u; dy < 2u; dy++)
                {
                    int8_t oy = (int8_t)((py << 1) + dy);
                    for(dx = 0u; dx < 2u; dx++)
                    {
                        int8_t ox = (int8_t)((px << 1) + dx);
                        cnn_acc_t acc = (cnn_acc_t)C2_B[ch2];
                        const int8_t *w = w_ch;
                        int8_t sky;
                        for(sky = 0; sky < 3; sky++)
                        {
                            int8_t iy = (int8_t)(oy + sky - 1);
                            uint8_t slot, rmask, s7;
                            int8_t skx;
                            if(iy < 0 || iy >= 7) { w += 24; continue; }
                            slot = (uint8_t)((uint8_t)iy & 3u);
                            rmask = p1_nz[slot];
                            if(rmask == 0u) { w += 24; continue; }
                            s7 = (uint8_t)(slot * 7u);
                            for(skx = 0; skx < 3; skx++, w += 8)
                            {
                                int8_t ix = (int8_t)(ox + skx - 1);
                                uint8_t pb, v;
                                if(ix < 0 || ix >= 7 || !(rmask & (uint8_t)(1u << (uint8_t)ix))) continue;
                                pb = (uint8_t)((s7 + (uint8_t)ix) << 2);
                                v = p1_a[pb + 0u]; if(v != 0u) acc += (int16_t)v * (int16_t)w[0];
                                v = p1_a[pb + 1u]; if(v != 0u) acc += (int16_t)v * (int16_t)w[1];
                                v = p1_a[pb + 2u]; if(v != 0u) acc += (int16_t)v * (int16_t)w[2];
                                v = p1_a[pb + 3u]; if(v != 0u) acc += (int16_t)v * (int16_t)w[3];
                                v = p1_b[pb + 0u]; if(v != 0u) acc += (int16_t)v * (int16_t)w[4];
                                v = p1_b[pb + 1u]; if(v != 0u) acc += (int16_t)v * (int16_t)w[5];
                                v = p1_b[pb + 2u]; if(v != 0u) acc += (int16_t)v * (int16_t)w[6];
                                v = p1_b[pb + 3u]; if(v != 0u) acc += (int16_t)v * (int16_t)w[7];
                            }
                        }
                        {
                            int16_t q = (int16_t)(acc >> 8);
                            if(q > 127) q = 127;
                            if(q > (int16_t)best) best = (uint8_t)q;
                        }
                    }
                }
                if(best != 0u)
                {
                    const int8_t *fw = FC_W[fidx];
                    for(c = 0u; c < 10u; c++)
                        scores[c] += (int16_t)best * (int16_t)fw[c];
                }
            }
        }
    }

    // Isolated single-digit LCD topological priors matching 16x16 MNIST normalization:
    // n_strokes=1 -> 32, aspect ratio bw/bh*64, full vertical height -> 127, centered -> 63.
    bw = (bbox != 0) ? (uint8_t)(bbox->xmax - bbox->xmin + 1u) : 1u;
    bh = (bbox != 0) ? (uint8_t)(bbox->ymax - bbox->ymin + 1u) : 1u;
    {
        uint16_t t1 = ((uint16_t)bw * 64u) / (uint16_t)(bh ? bh : 1u);
        topo[0] = 32u;
        topo[1] = (t1 > 127u) ? 127u : (uint8_t)t1;
        topo[2] = 127u;
        topo[3] = 63u;
    }
    for(k = 0u; k < 4u; k++)
    {
        uint8_t tv = topo[k];
        const int8_t *fw;
        if(tv == 0u) continue;
        fw = FC_W[216u + k];
        for(c = 0u; c < 10u; c++)
            scores[c] += (int16_t)tv * (int16_t)fw[c];
    }

    best_sc = scores[0];
    for(c = 1u; c < 10u; c++)
    {
        if(scores[c] > best_sc)
        {
            best_sc = scores[c];
            best_c = c;
        }
    }
    return best_c;
}

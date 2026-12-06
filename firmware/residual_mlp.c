#include "residual_mlp.h"

#include <math.h>

#include "residual_mlp_weights.h"

void residual_mlp_eval(const float x[RMLP_N_IN], float f_out[RMLP_N_OUT])
{
    float buf_a[RMLP_MAX_WIDTH];
    float buf_b[RMLP_MAX_WIDTH];
    float *in = buf_a;
    float *out = buf_b;

    for (int i = 0; i < RMLP_N_IN; ++i) {
        in[i] = (x[i] - RMLP_X_MEAN[i]) / RMLP_X_SCALE[i];
    }

    for (int l = 0; l < RMLP_N_LAYERS; ++l) {
        const int n_in = RMLP_DIMS[l];
        const int n_out = RMLP_DIMS[l + 1];
        const float *W = RMLP_W[l]; /* row-major [n_out][n_in] */
        const float *b = RMLP_B[l];
        for (int o = 0; o < n_out; ++o) {
            float acc = b[o];
            const float *row = &W[o * n_in];
            for (int i = 0; i < n_in; ++i) {
                acc += row[i] * in[i];
            }
            out[o] = (l < RMLP_N_LAYERS - 1 && acc < 0.0f) ? 0.0f : acc; /* ReLU on hidden layers */
        }
        float *tmp = in;
        in = out;
        out = tmp;
    }

    for (int k = 0; k < RMLP_N_OUT; ++k) {
        f_out[k] = in[k] * RMLP_Y_SCALE[k] + RMLP_Y_MEAN[k];
    }
}

void residual_mlp_eval_safe(const float x[RMLP_N_IN], int height_valid, float max_force_n, float f_out[RMLP_N_OUT])
{
    if (!height_valid) {
        for (int k = 0; k < RMLP_N_OUT; ++k) f_out[k] = 0.0f;
        return;
    }
    residual_mlp_eval(x, f_out);
    float n2 = 0.0f;
    for (int k = 0; k < RMLP_N_OUT; ++k) n2 += f_out[k] * f_out[k];
    const float n = sqrtf(n2);
    if (n > max_force_n && n > 0.0f) {
        const float s = max_force_n / n;
        for (int k = 0; k < RMLP_N_OUT; ++k) f_out[k] *= s;
    }
}

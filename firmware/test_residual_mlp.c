/* Host-side test harness: reads rows of 11 floats from stdin, prints 3 outputs per row.
 * Used by tests/test_firmware.py to check the C code against the numpy reference.
 *   gcc -O2 -std=c99 firmware/residual_mlp.c firmware/test_residual_mlp.c -lm -o build/test_mlp
 */
#include <stdio.h>

#include "residual_mlp.h"

int main(void)
{
    float x[11];
    float f[3];
    while (1) {
        for (int i = 0; i < 11; ++i) {
            if (scanf("%f", &x[i]) != 1) return 0;
        }
        residual_mlp_eval(x, f);
        printf("%.7e %.7e %.7e\n", f[0], f[1], f[2]);
    }
}

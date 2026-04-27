#include <stdio.h>
#include <math.h>
#include "carr_wavelet.h"

int main(void)
{
    /* Report which SIMD path will be used */
#if defined(CARR_HAS_AVX512)
    const char *simd = "AVX-512";
#elif defined(CARR_HAS_AVX2)
    const char *simd = "AVX2";
#elif defined(CARR_HAS_NEON)
    const char *simd = "NEON";
#else
    const char *simd = "scalar";
#endif

    printf("carr-wavelet basic example\n");
    printf("SIMD path: %s\n\n", simd);

    carr_lut_t   lut;
    carr_state_t st;

    carr_set_ftz();

    int rc = carr_bake(&lut, 100.0, 10100.0, 0.02, 2.0, 1.0, 0.0);
    if (rc != CARR_OK) {
        fprintf(stderr, "carr_bake failed: %d\n", rc);
        return 1;
    }

    carr_reset(&st);

    /* Synthetic signal: 20-tick sinusoid + fast 3-tick component */
    printf("%4s  %10s  %12s  %12s\n", "tick", "input", "re", "im");
    printf("----  ----------  ------------  ------------\n");

    for (int i = 0; i < 64; ++i) {
        const double x = 100.0
                       + 5.0  * sin(2.0 * M_PI * i / 20.0)
                       + 0.3  * sin(2.0 * M_PI * i / 3.0);
        double re, im;
        carr_tick(&st, &lut, x, &re, &im);
        printf("%4d  %10.4f  %12.6f  %12.6f\n", i, x, re, im);
    }

    return 0;
}

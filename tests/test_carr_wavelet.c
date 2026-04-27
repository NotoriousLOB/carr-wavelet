#include <stdio.h>
#include <math.h>
#include <stdint.h>
#include "carr_wavelet.h"

#define PASS(name)          printf("[PASS] %s\n", (name))
#define FAIL(name, msg)     do { fprintf(stderr, "[FAIL] %s: %s\n", (name), (msg)); \
                                 return 1; } while(0)
#define FAILF(name, fmt, ...) do { fprintf(stderr, "[FAIL] %s: " fmt "\n", \
                                           (name), __VA_ARGS__);           \
                                   return 1; } while(0)

/* Standard bake parameters: small but valid moments */
static const double MU1 = 1.0, MU2 = 1.01, DELTA = 0.0,
                    GA = 2.0, GB = 1.0;

/* Integration bake parameters: realistic equity scale */
static const double IMU1 = 100.0, IMU2 = 10100.0, IDELTA = 0.02,
                    IGA = 2.0, IGB = 1.0;

/* -------------------------------------------------------------------------
 * a. Admissibility: real coefficients must have zero mean
 * ------------------------------------------------------------------------- */
static int test_admissibility(void)
{
    carr_lut_t lut;
    if (carr_bake(&lut, MU1, MU2, DELTA, GA, GB, 0.0) != CARR_OK)
        FAIL("admissibility", "bake failed");

    double sum = 0.0;
    for (int i = 0; i < CARR_NF; ++i)
        sum += (double)lut.re[i];

    if (fabs(sum) >= 1e-5)
        FAILF("admissibility", "DC not removed: sum=%.3e", sum);

    PASS("admissibility");
    return 0;
}

/* -------------------------------------------------------------------------
 * b. L2 norm: real coefficients must have unit energy
 * ------------------------------------------------------------------------- */
static int test_l2_norm(void)
{
    carr_lut_t lut;
    if (carr_bake(&lut, MU1, MU2, DELTA, GA, GB, 0.0) != CARR_OK)
        FAIL("l2_norm", "bake failed");

    double energy = 0.0;
    for (int i = 0; i < CARR_NF; ++i) {
        double v = (double)lut.re[i];
        energy += v*v;
    }

    if (fabs(energy - 1.0) >= 1e-4)
        FAILF("l2_norm", "energy=%.6f (expected 1.0)", energy);

    PASS("l2_norm");
    return 0;
}

/* -------------------------------------------------------------------------
 * c. Impulse response: drain CARR_NF zeros after unit impulse -> output ~0
 * ------------------------------------------------------------------------- */
static int test_impulse_response(void)
{
    carr_lut_t lut;
    carr_state_t st;
    if (carr_bake(&lut, MU1, MU2, DELTA, GA, GB, 0.0) != CARR_OK)
        FAIL("impulse_response", "bake failed");
    carr_reset(&st);

    double re, im;
    carr_tick(&st, &lut, 1.0, &re, &im);

    for (int i = 0; i < CARR_NF; ++i)
        carr_tick(&st, &lut, 0.0, &re, &im);

    if (fabs(re) >= 1e-7 || fabs(im) >= 1e-7)
        FAILF("impulse_response", "residual re=%.3e im=%.3e after drain", re, im);

    PASS("impulse_response");
    return 0;
}

/* -------------------------------------------------------------------------
 * d. Architecture consistency: all SIMD paths must match scalar
 * ------------------------------------------------------------------------- */
static int test_arch_consistency(void)
{
    carr_lut_t lut;
    if (carr_bake(&lut, IMU1, IMU2, IDELTA, IGA, IGB, 0.0) != CARR_OK)
        FAIL("arch_consistency", "bake failed");

    carr_state_t st_scalar;
    carr_reset(&st_scalar);

#if defined(CARR_HAS_AVX512)
    carr_state_t st_avx512; carr_reset(&st_avx512);
#endif
#if defined(CARR_HAS_AVX2)
    carr_state_t st_avx2; carr_reset(&st_avx2);
#endif
#if defined(CARR_HAS_NEON)
    carr_state_t st_neon; carr_reset(&st_neon);
#endif

    for (int i = 0; i < 64; ++i) {
        const double x = sin((double)i * 0.1) * 100.0 + 50.0;
        double re_s, im_s;
        carr_tick_scalar(&st_scalar, &lut, x, &re_s, &im_s);

#if defined(CARR_HAS_AVX512)
        {
            double re_v, im_v;
            carr_tick_avx512(&st_avx512, &lut, x, &re_v, &im_v);
            if (fabs(re_v - re_s) >= 1e-10 || fabs(im_v - im_s) >= 1e-10)
                FAILF("arch_consistency",
                      "avx512 tick %d: re_diff=%.3e im_diff=%.3e",
                      i, fabs(re_v-re_s), fabs(im_v-im_s));
        }
#endif
#if defined(CARR_HAS_AVX2)
        {
            double re_v, im_v;
            carr_tick_avx2(&st_avx2, &lut, x, &re_v, &im_v);
            if (fabs(re_v - re_s) >= 1e-10 || fabs(im_v - im_s) >= 1e-10)
                FAILF("arch_consistency",
                      "avx2 tick %d: re_diff=%.3e im_diff=%.3e",
                      i, fabs(re_v-re_s), fabs(im_v-im_s));
        }
#endif
#if defined(CARR_HAS_NEON)
        {
            double re_v, im_v;
            carr_tick_neon(&st_neon, &lut, x, &re_v, &im_v);
            if (fabs(re_v - re_s) >= 1e-10 || fabs(im_v - im_s) >= 1e-10)
                FAILF("arch_consistency",
                      "neon tick %d: re_diff=%.3e im_diff=%.3e",
                      i, fabs(re_v-re_s), fabs(im_v-im_s));
        }
#endif
    }

    PASS("arch_consistency");
    return 0;
}

/* -------------------------------------------------------------------------
 * e. Invalid parameter rejection
 * ------------------------------------------------------------------------- */
static int test_invalid_params(void)
{
    carr_lut_t lut;

    if (carr_bake(NULL, 1.0, 2.0, 0.0, 1.0, 1.0, 0.0) != CARR_ERR_NULL)
        FAIL("invalid_params", "expected CARR_ERR_NULL for NULL lut");
    if (carr_bake(&lut, 0.0, 2.0, 0.0, 1.0, 1.0, 0.0) != CARR_ERR_MOMENTS)
        FAIL("invalid_params", "expected CARR_ERR_MOMENTS for mu1=0");
    if (carr_bake(&lut, -1.0, 2.0, 0.0, 1.0, 1.0, 0.0) != CARR_ERR_MOMENTS)
        FAIL("invalid_params", "expected CARR_ERR_MOMENTS for mu1<0");
    if (carr_bake(&lut, 1.0, 0.5, 0.0, 1.0, 1.0, 0.0) != CARR_ERR_MOMENTS)
        FAIL("invalid_params", "expected CARR_ERR_MOMENTS for mu2<=mu1^2");
    if (carr_bake(&lut, 1.0, 2.0, 0.0, 0.0, 1.0, 0.0) != CARR_ERR_PARAM)
        FAIL("invalid_params", "expected CARR_ERR_PARAM for g_alpha=0");
    if (carr_bake(&lut, 1.0, 2.0, 0.0, 1.0, -1.0, 0.0) != CARR_ERR_PARAM)
        FAIL("invalid_params", "expected CARR_ERR_PARAM for g_beta<0");

    PASS("invalid_params");
    return 0;
}

/* -------------------------------------------------------------------------
 * f. Full integration cycle: bake -> reset -> tick, all outputs finite
 * ------------------------------------------------------------------------- */
static int test_integration_cycle(void)
{
    carr_lut_t lut;
    carr_state_t st;

    if (carr_bake(&lut, IMU1, IMU2, IDELTA, IGA, IGB, 0.0) != CARR_OK)
        FAIL("integration_cycle", "bake failed");
    carr_reset(&st);

    int any_nonzero = 0;
    for (int i = 0; i < 100; ++i) {
        const double x = 100.0 + 0.5 * sin((double)i * 0.05);
        double re, im;
        carr_tick(&st, &lut, x, &re, &im);
        if (!isfinite(re) || !isfinite(im))
            FAILF("integration_cycle", "non-finite output at tick %d", i);
        if (fabs(re) > 1e-10)
            any_nonzero = 1;
    }

    if (!any_nonzero)
        FAIL("integration_cycle", "all re outputs were zero (filter inactive)");

    PASS("integration_cycle");
    return 0;
}

/* -------------------------------------------------------------------------
 * g. Ring buffer wraparound: constant input -> stable output after fill
 * ------------------------------------------------------------------------- */
static int test_ring_buffer_wrap(void)
{
    carr_lut_t lut;
    carr_state_t st;

    if (carr_bake(&lut, IMU1, IMU2, IDELTA, IGA, IGB, 0.0) != CARR_OK)
        FAIL("ring_buffer_wrap", "bake failed");
    carr_reset(&st);

    double re150 = 0.0, im150 = 0.0, re = 0.0, im = 0.0;
    for (int i = 0; i < 200; ++i) {
        carr_tick(&st, &lut, 1.0, &re, &im);
        if (i == 150) { re150 = re; im150 = im; }
    }

    if (fabs(re - re150) >= 1e-10 || fabs(im - im150) >= 1e-10)
        FAILF("ring_buffer_wrap",
              "output not stable: re_diff=%.3e im_diff=%.3e",
              fabs(re-re150), fabs(im-im150));

    PASS("ring_buffer_wrap");
    return 0;
}

/* -------------------------------------------------------------------------
 * main
 * ------------------------------------------------------------------------- */
int main(void)
{
    int rc = 0;
    rc |= test_admissibility();
    rc |= test_l2_norm();
    rc |= test_impulse_response();
    rc |= test_arch_consistency();
    rc |= test_invalid_params();
    rc |= test_integration_cycle();
    rc |= test_ring_buffer_wrap();

    if (rc == 0)
        printf("All tests passed.\n");
    return rc;
}

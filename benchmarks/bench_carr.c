#include <stdio.h>
#include <math.h>
#include "carr_wavelet.h"

/* -------------------------------------------------------------------------
 * Platform timing
 * ------------------------------------------------------------------------- */
#if defined(__x86_64__) || defined(__amd64__)
#  include <stdint.h>
static inline uint64_t carr_rdtsc(void)
{
    uint64_t t;
    __asm__ __volatile__("rdtsc; shlq $32,%%rdx; orq %%rdx,%%rax"
                         : "=a"(t) : : "rdx");
    return t;
}
#  define CARR_BENCH_CYCLES 1
#else
#  include <time.h>
static inline uint64_t carr_monotonic_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#  define CARR_BENCH_CYCLES 0
#endif

/* -------------------------------------------------------------------------
 * Thin non-inline wrappers so we can take function pointers to static inlines
 * ------------------------------------------------------------------------- */
static void scalar_wrap(carr_state_t *st, const carr_lut_t *lut,
                        double x, double *re, double *im)
{ carr_tick_scalar(st, lut, x, re, im); }

#if defined(CARR_HAS_AVX2)
static void avx2_wrap(carr_state_t *st, const carr_lut_t *lut,
                      double x, double *re, double *im)
{ carr_tick_avx2(st, lut, x, re, im); }
#endif

#if defined(CARR_HAS_AVX512)
static void avx512_wrap(carr_state_t *st, const carr_lut_t *lut,
                        double x, double *re, double *im)
{ carr_tick_avx512(st, lut, x, re, im); }
#endif

#if defined(CARR_HAS_NEON)
static void neon_wrap(carr_state_t *st, const carr_lut_t *lut,
                      double x, double *re, double *im)
{ carr_tick_neon(st, lut, x, re, im); }
#endif

/* -------------------------------------------------------------------------
 * Benchmark a single variant
 * ------------------------------------------------------------------------- */
typedef void (*tick_fn)(carr_state_t*, const carr_lut_t*, double, double*, double*);

static void bench_variant(const char *name, tick_fn fn, const carr_lut_t *lut)
{
    carr_state_t st;
    carr_reset(&st);

    double re = 0.0, im = 0.0;
    const int WARMUP = 1000;
    const int N      = 1000000;

    for (int i = 0; i < WARMUP; ++i) {
        double x = 100.0 + (double)(i % 16) * 0.1;
        fn(&st, lut, x, &re, &im);
    }
    carr_reset(&st);

#if CARR_BENCH_CYCLES
    uint64_t t0 = carr_rdtsc();
    for (int i = 0; i < N; ++i) {
        double x = 100.0 + (double)(i & 0xF) * 0.1;
        fn(&st, lut, x, &re, &im);
    }
    uint64_t elapsed = carr_rdtsc() - t0;
    printf("%-12s  %7.2f cycles/tick  (re=%.6f)\n",
           name, (double)elapsed / N, re);
#else
    uint64_t t0 = carr_monotonic_ns();
    for (int i = 0; i < N; ++i) {
        double x = 100.0 + (double)(i & 0xF) * 0.1;
        fn(&st, lut, x, &re, &im);
    }
    uint64_t elapsed = carr_monotonic_ns() - t0;
    printf("%-12s  %7.2f ns/tick  (re=%.6f)\n",
           name, (double)elapsed / N, re);
#endif
}

/* -------------------------------------------------------------------------
 * main
 * ------------------------------------------------------------------------- */
int main(void)
{
    carr_set_ftz();

    carr_lut_t lut;
    int rc = carr_bake(&lut, 100.0, 10100.0, 0.02, 2.0, 1.0, 0.0);
    if (rc != CARR_OK) {
        fprintf(stderr, "carr_bake failed: %d\n", rc);
        return 1;
    }

#if CARR_BENCH_CYCLES
    printf("Benchmarking (1M ticks each, warm-up 1k, reporting cycles/tick)\n\n");
#else
    printf("Benchmarking (1M ticks each, warm-up 1k, reporting ns/tick)\n\n");
#endif

    bench_variant("scalar",  scalar_wrap,  &lut);
#if defined(CARR_HAS_AVX2)
    bench_variant("avx2",    avx2_wrap,    &lut);
#endif
#if defined(CARR_HAS_AVX512)
    bench_variant("avx512",  avx512_wrap,  &lut);
#endif
#if defined(CARR_HAS_NEON)
    bench_variant("neon",    neon_wrap,    &lut);
#endif

    return 0;
}

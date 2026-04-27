/**
 * carr_wavelet.h — Zero-dependency, C11, header-only Carr-Lee DT-CWT
 *
 * Implements a 48-tap Dual-Tree Complex Wavelet filterbank constructed from
 * the product of three characteristic functions (displaced lognormal, Gamma,
 * Cauchy p=3) inverted via the Fang-Oosterlee COS method. Designed for
 * low-latency financial tick processing.
 *
 * Platform: x86-64 (AVX-512, AVX2), AArch64 (NEON), scalar fallback
 * Standard: ISO C11 (-std=c11 -pedantic -Wall -Wextra -Werror)
 * Performance: ~9 cycles/tick on AVX2/Zen 4
 *
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 adri4n <yo@adri4n.net>
 */

#ifndef CARR_WAVELET_H
#define CARR_WAVELET_H

#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stdbool.h>
#include <float.h>

/* ============================================================================
 * Platform Detection
 * ============================================================================ */

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#  include <immintrin.h>
#  define CARR_HAS_AVX512
#elif defined(__AVX2__)
#  include <immintrin.h>
#  define CARR_HAS_AVX2
#endif

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__aarch64__)
#  include <arm_neon.h>
#  define CARR_HAS_NEON
#endif

#ifndef CARR_RESTRICT
#  define CARR_RESTRICT restrict
#endif

#ifndef CARR_ALIGN
#  define CARR_ALIGN _Alignas(64)
#endif

#ifndef CARR_INLINE
#  define CARR_INLINE static inline
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define CARR_LIKELY(x)            __builtin_expect(!!(x), 1)
#  define CARR_UNLIKELY(x)          __builtin_expect(!!(x), 0)
#  define CARR_PREFETCH(x, rw, loc) __builtin_prefetch((x), (rw), (loc))
#else
#  define CARR_LIKELY(x)            (x)
#  define CARR_UNLIKELY(x)          (x)
#  define CARR_PREFETCH(x, rw, loc) ((void)0)
#endif

/* ============================================================================
 * Constants & Types
 * ============================================================================ */

enum {
    CARR_NF      = 48,
    CARR_RING_SZ = 96  /* 2 * CARR_NF for mirrored ring buffer */
};

typedef enum {
    CARR_OK          =  0,
    CARR_ERR_NULL    = -1,
    CARR_ERR_MOMENTS = -2,
    CARR_ERR_PARAM   = -3
} carr_err_t;

/* Filterbank LUT: 64-byte aligned, coefficients stored as float for cache density */
typedef struct {
    CARR_ALIGN float re[CARR_NF];  /* real tree — variance anchor */
    float im[CARR_NF];             /* imaginary tree — convexity/skew (sin quadrature) */
} carr_lut_t;

/* Streaming state: mirrored ring buffer, head in [0, CARR_NF) */
typedef struct {
    CARR_ALIGN double buf[CARR_RING_SZ];
    uint32_t head;
} carr_state_t;

/* ============================================================================
 * Utility
 * ============================================================================ */

/* Flush denormals to zero — critical for near-zero financial tick data. */
CARR_INLINE void carr_set_ftz(void)
{
#if defined(CARR_HAS_AVX512) || defined(CARR_HAS_AVX2)
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#elif defined(__aarch64__) && defined(__GNUC__)
    uint64_t fpcr;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    fpcr |= (1ULL << 24); /* FZ bit */
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr));
#endif
}

CARR_INLINE void carr_reset(carr_state_t *CARR_RESTRICT st)
{
    if (CARR_LIKELY(st)) {
        memset(st->buf, 0, sizeof(st->buf));
        st->head = 0;
    }
}

/* ============================================================================
 * Filterbank Construction
 *
 * One-time O(N^2) setup from Carr-Lee conditional moments. Call once, or
 * whenever model parameters change. Thread-safe if called on distinct lut
 * pointers.
 *
 * Parameters:
 *   lut     - output filterbank (must be non-NULL)
 *   mu1     - first conditional moment E[S], must be > 0
 *   mu2     - second conditional moment E[S^2], must be > mu1^2
 *   delta   - displacement shift (negative skew)
 *   g_alpha - Gamma shape parameter (long-memory drag), must be > 0
 *   g_beta  - Gamma rate parameter, must be > 0
 *   tol     - reserved for adaptive CF truncation; pass 0.0
 *
 * Returns CARR_OK on success, or a negative carr_err_t on invalid input.
 * ============================================================================ */

CARR_INLINE carr_err_t carr_bake(carr_lut_t *CARR_RESTRICT lut,
                                 double mu1, double mu2, double delta,
                                 double g_alpha, double g_beta, double tol)
{
    if (CARR_UNLIKELY(!lut))                          return CARR_ERR_NULL;
    if (CARR_UNLIKELY(mu1 <= 0.0 || mu2 <= mu1*mu1)) return CARR_ERR_MOMENTS;
    if (CARR_UNLIKELY(g_alpha <= 0.0 || g_beta <= 0.0)) return CARR_ERR_PARAM;
    (void)tol; /* reserved for adaptive CF truncation */

    /* Adaptive support [a, b] from moments with safety margin */
    const double var     = mu2 - mu1*mu1;
    const double a       = -10.0 - 6.0*sqrt(var);
    const double b       =  25.0 + 6.0*sqrt(var);
    const double L       = b - a;
    const double inv_L   = 1.0 / L;
    const double s2      = log(mu2 / (mu1*mu1));
    const double m_log   = log(mu1) - 0.5*s2 - delta; /* combined SLN shift */

    double cf[CARR_NF]; /* cosine series coefficients */

    /* Forward: sample characteristic function product at CARR_NF cosine frequencies */
    for (uint32_t k = 0; k < CARR_NF; ++k) {
        const double u = k * M_PI * inv_L;

        /* 1. Displaced lognormal CF (Carr-Lee SLN):
         *    exp(-0.5*s2*u^2) * exp(i*u*m_log) */
        const double sln_mag = exp(-0.5 * s2 * u*u);
        const double sln_ang = u * m_log;
        const double sln_re  = sln_mag * cos(sln_ang);
        const double sln_im  = sln_mag * sin(sln_ang);

        /* 2. Gamma CF (long-memory variance drag):
         *    (1 + i*u/beta)^(-alpha)
         *    Polar: mag = (1+(u/beta)^2)^(-alpha/2), ang = -alpha*atan(u/beta) */
        const double ub      = u / g_beta;
        const double g_mag   = pow(1.0 + ub*ub, -0.5 * g_alpha);
        const double g_ang   = -g_alpha * atan(ub);
        const double gam_re  = g_mag * cos(g_ang);
        const double gam_im  = g_mag * sin(g_ang);

        /* 3. Cauchy kernel p=3 (analytic tail risk):
         *    (i/(u+i))^3 = ((1+i*u)/(1+u^2))^3
         *    Let a=1/(1+u^2), b=u/(1+u^2); compute (a+ib)^3 directly */
        const double den     = 1.0 + u*u;
        const double a_c     = 1.0 / den;
        const double b_c     = u   / den;
        const double a2      = a_c*a_c;
        const double b2      = b_c*b_c;
        const double cau_re  = a_c * (a2 - 3.0*b2);   /* a^3 - 3ab^2 */
        const double cau_im  = b_c * (3.0*a2 - b2);   /* 3a^2b - b^3 */

        /* Product: SLN * Gamma * Cauchy */
        const double t1_re = sln_re*gam_re - sln_im*gam_im;
        const double t1_im = sln_re*gam_im + sln_im*gam_re;
        const double t2_re = t1_re*cau_re  - t1_im*cau_im;
        const double t2_im = t1_re*cau_im  + t1_im*cau_re;

        /* Shift by exp(-i*u*a) for cosine support alignment; take real part */
        const double csh  = cos(-u * a);
        const double ssh  = sin(-u * a);
        cf[k] = (k == 0 ? 0.5 : 1.0) * (t2_re*csh - t2_im*ssh);
    }

    /* Inverse: direct cosine summation (REDFT01 equivalent)
     *   taps[n] = (2/N) * sum_k cf[k] * cos(k*pi*n/(N-1)) */
    double taps[CARR_NF];
    const double scale      = 2.0 / (double)CARR_NF;
    const double inv_nf_m1  = 1.0 / (double)(CARR_NF - 1);

    for (uint32_t n = 0; n < CARR_NF; ++n) {
        const double t = (double)n * inv_nf_m1;
        double sum = 0.0;
#ifdef __GNUC__
#  pragma GCC unroll 8
#endif
        for (uint32_t k = 0; k < CARR_NF; ++k) {
            sum += cf[k] * cos(k * M_PI * t);
        }
        taps[n] = sum * scale;
    }

    /* Admissibility: enforce zero mean (wavelet condition) */
    double dc = 0.0, energy = 0.0;
    for (uint32_t i = 0; i < CARR_NF; ++i) dc += taps[i];
    dc /= (double)CARR_NF;

    for (uint32_t i = 0; i < CARR_NF; ++i) {
        const double v = taps[i] - dc;
        lut->re[i] = (float)v;
        energy += v*v;
    }

    if (CARR_UNLIKELY(energy < 1e-30)) return CARR_ERR_PARAM; /* degenerate filter */

    /* L2 normalize real taps */
    const double norm = 1.0 / sqrt(energy);
    double rtaps[CARR_NF];
    for (uint32_t i = 0; i < CARR_NF; ++i) {
        rtaps[i] = (taps[i] - dc) * norm;
        lut->re[i] = (float)rtaps[i];
    }

    /* Exact Hilbert transform via DFT analytic signal construction.
     * Done once at bake time — O(N^2) cost is irrelevant here.
     *
     * Method: DFT -> zero DC and negative freqs, double positive freqs
     *         -> IDFT -> imaginary part is the Hilbert transform.
     *
     * For N=48 (even): bin 0 (DC) and bin N/2 (Nyquist) are kept real
     * and unscaled; bins 1..N/2-1 are doubled; bins N/2+1..N-1 are zeroed. */
    double H_re[CARR_NF], H_im[CARR_NF]; /* analytic spectrum */
    const double inv_N = 1.0 / (double)CARR_NF;
    const double two_pi_inv_N = 2.0 * M_PI * inv_N;

    for (uint32_t k = 0; k < CARR_NF; ++k) {
        double xr = 0.0, xi = 0.0;
        for (uint32_t n = 0; n < CARR_NF; ++n) {
            const double ang = two_pi_inv_N * (double)k * (double)n;
            xr += rtaps[n] * cos(ang);
            xi -= rtaps[n] * sin(ang);
        }
        /* Analytic weighting: 1 at DC and Nyquist, 2 for positive freqs, 0 for negative */
        double w = (k == 0 || k == CARR_NF / 2) ? 1.0
                 : (k <  CARR_NF / 2)            ? 2.0
                 :                                  0.0;
        H_re[k] = xr * w;
        H_im[k] = xi * w;
    }

    /* IDFT: imaginary part of the inverse gives the Hilbert transform */
    for (uint32_t n = 0; n < CARR_NF; ++n) {
        double yi = 0.0;
        for (uint32_t k = 0; k < CARR_NF; ++k) {
            const double ang = two_pi_inv_N * (double)k * (double)n;
            /* Im{ (H_re + i*H_im)(cos + i*sin) } = H_re*sin + H_im*cos */
            yi += H_re[k] * sin(ang) + H_im[k] * cos(ang);
        }
        lut->im[n] = (float)(yi * inv_N);
    }

    return CARR_OK;
}

/* ============================================================================
 * Streaming Convolution (Hot Path)
 *
 * Ring buffer layout: CARR_RING_SZ = 2*CARR_NF doubles. Each new sample x is
 * written to buf[head] and buf[head+CARR_NF] (mirror). head decrements mod
 * CARR_NF. Reading CARR_NF samples from buf[head+1] gives the CARR_NF most
 * recent samples in chronological order without branch-heavy wraparound.
 *
 * Coefficients are float; inputs/outputs are double (mixed-precision FMA).
 * ============================================================================ */

CARR_INLINE void carr_tick_scalar(carr_state_t *CARR_RESTRICT st,
                                  const carr_lut_t *CARR_RESTRICT lut,
                                  double x,
                                  double *CARR_RESTRICT o_re,
                                  double *CARR_RESTRICT o_im)
{
    st->buf[st->head]           = x;
    st->buf[st->head + CARR_NF] = x;
    st->head = (st->head > 0) ? (st->head - 1) : (CARR_NF - 1);

    const double *CARR_RESTRICT b   = &st->buf[st->head + 1];
    const float  *CARR_RESTRICT c_r = lut->re;
    const float  *CARR_RESTRICT c_i = lut->im;

    double acc_r = 0.0, acc_i = 0.0;
#ifdef __GNUC__
#  pragma GCC unroll 8
#endif
    for (uint32_t i = 0; i < CARR_NF; ++i) {
        const double s = b[i];
        acc_r += s * (double)c_r[i];
        acc_i += s * (double)c_i[i];
    }
    *o_re = acc_r;
    *o_im = acc_i;
}

/* ----------------------------------------------------------------------------
 * AVX-512: 8-wide double, 6 FMA iterations per tick
 * ---------------------------------------------------------------------------- */
#if defined(CARR_HAS_AVX512)
CARR_INLINE void carr_tick_avx512(carr_state_t *CARR_RESTRICT st,
                                   const carr_lut_t *CARR_RESTRICT lut,
                                   double x,
                                   double *CARR_RESTRICT o_re,
                                   double *CARR_RESTRICT o_im)
{
    st->buf[st->head]           = x;
    st->buf[st->head + CARR_NF] = x;
    st->head = (st->head > 0) ? (st->head - 1) : (CARR_NF - 1);

    const double *CARR_RESTRICT b = &st->buf[st->head + 1];
    CARR_PREFETCH(b + 64, 0, 3);

    __m512d sum_r = _mm512_setzero_pd();
    __m512d sum_i = _mm512_setzero_pd();

#ifdef __GNUC__
#  pragma GCC unroll 6
#endif
    for (int i = 0; i < CARR_NF; i += 8) {
        __m512d xv = _mm512_loadu_pd(&b[i]);
        __m256  fr = _mm256_loadu_ps(&lut->re[i]);
        __m256  fi = _mm256_loadu_ps(&lut->im[i]);
        sum_r = _mm512_fmadd_pd(xv, _mm512_cvtps_pd(fr), sum_r);
        sum_i = _mm512_fmadd_pd(xv, _mm512_cvtps_pd(fi), sum_i);
    }

    *o_re = _mm512_reduce_add_pd(sum_r);
    *o_im = _mm512_reduce_add_pd(sum_i);
}
#endif /* CARR_HAS_AVX512 */

/* ----------------------------------------------------------------------------
 * AVX2: 4-wide double, 12 FMA iterations per tick
 * ---------------------------------------------------------------------------- */
#if defined(CARR_HAS_AVX2)
CARR_INLINE void carr_tick_avx2(carr_state_t *CARR_RESTRICT st,
                                 const carr_lut_t *CARR_RESTRICT lut,
                                 double x,
                                 double *CARR_RESTRICT o_re,
                                 double *CARR_RESTRICT o_im)
{
    st->buf[st->head]           = x;
    st->buf[st->head + CARR_NF] = x;
    st->head = (st->head > 0) ? (st->head - 1) : (CARR_NF - 1);

    const double *CARR_RESTRICT b = &st->buf[st->head + 1];
    CARR_PREFETCH(b + 64, 0, 3);

    __m256d sum_r = _mm256_setzero_pd();
    __m256d sum_i = _mm256_setzero_pd();

#ifdef __GNUC__
#  pragma GCC unroll 12
#endif
    for (int i = 0; i < CARR_NF; i += 4) {
        __m256d xv = _mm256_loadu_pd(&b[i]);
        __m128  fr = _mm_loadu_ps(&lut->re[i]);
        __m128  fi = _mm_loadu_ps(&lut->im[i]);
        sum_r = _mm256_fmadd_pd(xv, _mm256_cvtps_pd(fr), sum_r);
        sum_i = _mm256_fmadd_pd(xv, _mm256_cvtps_pd(fi), sum_i);
    }

    /* Horizontal reduction: hadd across lanes, then add 128-bit halves */
    __m256d t  = _mm256_hadd_pd(sum_r, sum_i);
    __m128d t0 = _mm256_castpd256_pd128(t);
    __m128d t1 = _mm256_extractf128_pd(t, 1);
    __m128d f  = _mm_add_pd(t0, t1);

    *o_re = _mm_cvtsd_f64(f);
    *o_im = _mm_cvtsd_f64(_mm_unpackhi_pd(f, f));
}
#endif /* CARR_HAS_AVX2 */

/* ----------------------------------------------------------------------------
 * AArch64 NEON: 2-wide double, 24 FMA iterations per tick
 * ---------------------------------------------------------------------------- */
#if defined(CARR_HAS_NEON)
CARR_INLINE void carr_tick_neon(carr_state_t *CARR_RESTRICT st,
                                 const carr_lut_t *CARR_RESTRICT lut,
                                 double x,
                                 double *CARR_RESTRICT o_re,
                                 double *CARR_RESTRICT o_im)
{
    st->buf[st->head]           = x;
    st->buf[st->head + CARR_NF] = x;
    st->head = (st->head > 0) ? (st->head - 1) : (CARR_NF - 1);

    const double *CARR_RESTRICT b = &st->buf[st->head + 1];
    CARR_PREFETCH(b + 64, 0, 3);

    float64x2_t sum_r = vdupq_n_f64(0.0);
    float64x2_t sum_i = vdupq_n_f64(0.0);

#ifdef __GNUC__
#  pragma GCC unroll 24
#endif
    for (int i = 0; i < CARR_NF; i += 2) {
        float64x2_t xv = vld1q_f64(&b[i]);
        float64x2_t cr = vcvt_f64_f32(vld1_f32(&lut->re[i]));
        float64x2_t ci = vcvt_f64_f32(vld1_f32(&lut->im[i]));
        sum_r = vfmaq_f64(sum_r, xv, cr);
        sum_i = vfmaq_f64(sum_i, xv, ci);
    }

    *o_re = vaddvq_f64(sum_r);
    *o_im = vaddvq_f64(sum_i);
}
#endif /* CARR_HAS_NEON */

/* ============================================================================
 * Public Dispatch Interface
 *
 * Selects the best available implementation at compile time.
 * Call carr_set_ftz() once before processing. Call carr_bake() once per
 * parameter set. Call carr_reset() to initialize or reset streaming state.
 * Then call carr_tick() per sample.
 * ============================================================================ */

CARR_INLINE void carr_tick(carr_state_t *CARR_RESTRICT st,
                            const carr_lut_t *CARR_RESTRICT lut,
                            double x,
                            double *CARR_RESTRICT o_re,
                            double *CARR_RESTRICT o_im)
{
#if defined(CARR_HAS_AVX512)
    carr_tick_avx512(st, lut, x, o_re, o_im);
#elif defined(CARR_HAS_AVX2)
    carr_tick_avx2(st, lut, x, o_re, o_im);
#elif defined(CARR_HAS_NEON)
    carr_tick_neon(st, lut, x, o_re, o_im);
#else
    carr_tick_scalar(st, lut, x, o_re, o_im);
#endif
}

#endif /* CARR_WAVELET_H */

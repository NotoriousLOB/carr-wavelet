# Carr Wavelet

A zero-dependency, header-only C11 library implementing a 48-tap Dual-Tree Complex Wavelet Transform (DT-CWT) for low-latency financial tick processing. The filterbank is constructed from the product of three characteristic functions — displaced lognormal, Gamma, and Cauchy — inverted via the Fang-Oosterlee cosine (COS) method. On x86-64 with AVX2, the hot path runs at approximately 9 clock cycles per tick. The library targets x86-64 (AVX-512, AVX2) and AArch64 (NEON) with a portable scalar fallback.

## Mathematical Overview

### Characteristic function product

The mother wavelet is defined in the frequency domain as a product of three components:

```
Phi(u) = Phi_SLN(u) * Phi_Gamma(u) * Phi_Cauchy(u)
```

**Displaced lognormal (SLN)** — variance anchor, captures bulk price diffusion with negative skew:

```
Phi_SLN(u; mu1, mu2, delta) = exp(-0.5 * s2 * u^2) * exp(i*u*(log(mu1) - 0.5*s2 - delta))
  where s2 = log(mu2 / mu1^2)
```

**Gamma envelope** — long-memory variance drag, prevents false positives from transient spikes:

```
Phi_Gamma(u; alpha, beta) = (1 + i*u/beta)^(-alpha)
  Polar: mag = (1 + (u/beta)^2)^(-alpha/2),  angle = -alpha * atan(u/beta)
```

**Cauchy kernel p=3** — analytic tail risk, captures jump discontinuities:

```
Phi_Cauchy(u) = (i / (u + i))^3 = ((1 + i*u) / (1 + u^2))^3
```

### COS method inversion (Fang-Oosterlee)

The cosine series coefficients are sampled at `CARR_NF = 48` frequencies on an adaptively chosen support `[a, b]`:

```
a = -10 - 6*sqrt(var),   b = 25 + 6*sqrt(var),   L = b - a
u_k = k * pi / L,   k = 0..47

cf[k] = (k==0 ? 0.5 : 1.0) * Re{ Phi(u_k) * exp(-i*u_k*a) }
```

The filterbank taps are recovered by direct cosine summation:

```
taps[n] = (2/N) * sum_{k=0}^{N-1} cf[k] * cos(k * pi * n / (N-1))
```

The taps are then zero-meaned (admissibility condition) and L2-normalized.

### Dual-tree construction

The imaginary tree is the exact discrete Hilbert transform of the real taps, computed once at bake time via the DFT analytic signal method:

1. DFT the normalized real taps
2. Zero the DC and negative-frequency bins, double the positive-frequency bins (Nyquist bin unchanged)
3. IDFT — the imaginary part is the Hilbert transform

This is O(N²) but runs only during bake. The real output tracks variance (analogous to Vega); the imaginary output tracks convexity and skew (analogous to Vanna/Volga).

## Parameters

| Parameter | Meaning | Constraint | Typical range (equity) |
|-----------|---------|-----------|------------------------|
| `mu1` | First conditional moment E[S] | > 0 | 50 .. 5000 |
| `mu2` | Second conditional moment E[S^2] | > mu1^2 | mu1^2 + eps .. mu1^2 * 1.5 |
| `delta` | Displacement shift | any | -2.0 .. 2.0 |
| `g_alpha` | Gamma shape (long-memory drag) | > 0 | 1.0 .. 5.0 |
| `g_beta` | Gamma rate | > 0 | 0.5 .. 5.0 |
| `tol` | Reserved for adaptive CF truncation | — | 0.0 |

Parameters must be supplied externally, for example from realized moments of a return series.

## API Reference

```c
void carr_set_ftz(void)
```
Enables flush-to-zero and denormals-to-zero mode for the current thread. Call once before processing. Prevents denormal slowdown on near-zero financial data.

```c
carr_err_t carr_bake(carr_lut_t *lut,
                     double mu1, double mu2, double delta,
                     double g_alpha, double g_beta, double tol)
```
Constructs the 48-tap filterbank LUT from conditional moments. O(N^2) in setup cost. Returns `CARR_OK` (0) on success, or `CARR_ERR_NULL` (-1), `CARR_ERR_MOMENTS` (-2), or `CARR_ERR_PARAM` (-3) on invalid input.

```c
void carr_reset(carr_state_t *st)
```
Zeroes the ring buffer and resets the head pointer. Call before starting a new tick stream.

```c
void carr_tick(carr_state_t *st, const carr_lut_t *lut,
               double x, double *o_re, double *o_im)
```
Processes one sample `x` and writes the real and imaginary wavelet outputs. Dispatches to the best available SIMD path at compile time. This is the hot-path function.

```c
void carr_tick_scalar(...)
void carr_tick_avx2(...)    /* x86-64 AVX2 only */
void carr_tick_avx512(...)  /* x86-64 AVX-512 only */
void carr_tick_neon(...)    /* AArch64 NEON only */
```
Architecture-specific variants. Available when the corresponding `CARR_HAS_*` macro is defined. Useful for benchmarking and testing.

Stack and static allocation of `carr_lut_t` and `carr_state_t` respect the `_Alignas(64)` on the first member. For heap allocation use `aligned_alloc(64, sizeof(carr_lut_t))`.

## Build

```sh
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build .
ctest --output-on-failure
./bench_carr
```

With ASan and UBSan:

```sh
cmake -DCARR_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug ..
cmake --build .
ctest --output-on-failure
```

Single-file manual build (requires `-lm`):

```sh
gcc -std=c11 -march=native -O3 -Wall -Wextra -Werror -pedantic \
    -Wno-unknown-pragmas -o example examples/example_basic.c -lm
```

## Benchmark Results

Results on AArch64 Tegra (Clang 22, `-march=native -O3`):

| Platform | SIMD | ns/tick |
|----------|------|---------|
| AArch64 Tegra | scalar (auto-vectorized) | 1.78 |
| AArch64 Tegra | NEON | 2.35 |

Results on x86-64 with AVX2:

| Platform | SIMD | Cycles/tick |
|----------|------|-------------|
| x86-64 Zen 4 | AVX2 | ~9 |

## Limitations

- The imaginary tree is the exact discrete Hilbert transform of the real taps (computed via DFT at bake time). No approximation is introduced in the dual-tree construction itself.
- Parameters (`mu1`, `mu2`, `delta`, `g_alpha`, `g_beta`) must be calibrated externally. No auto-fitting or moment estimation is provided.
- `CARR_NF = 48` is fixed at compile time. Changing it requires modifying the header and rebuilding.
- The COS method introduces an inherent maximum L1 approximation error of approximately 8.1e-8 at N=48 (from the PDF, Table 1). This error grows for parameters with very large variance or extreme displacement.
- Filterbank coefficients are stored as `float`. The mixed-precision dot product (float coefficients, double input) introduces roughly 1e-7 error per tick relative to a full double-precision reference.
- `tol` is accepted by `carr_bake` but has no effect. It is reserved for a future adaptive CF truncation feature.

## License

MIT — see LICENSE

## Baseline

Workload: `--sigma=2.5 --window=3 --maxiters=5 --repeat=100 --profile-c`
Input: 160x192 float64, deterministic seed 42, 348 hits (1.133%).

- Output parity: exact.
- Unprofiled benchmark path: `fsigma_clip` 0.712 ms/call; `sigma_clip` 3.346 ms/call; 4.70x.
- C profile over 300 instrumented calls: `lane_sum` 53.889 ms, `lane_thresholds` 51.700 ms, `lane_variance` 10.472 ms.
- Instrumented `clip_total`: 255.439 ms, about 0.851 ms/call. Profile timers add overhead; nested operation totals overlap with `clip_total`.

The three lane operations are the optimization targets, in that order. Keep the unprofiled benchmark timings as the primary speed comparison and verify exact parity after each change.

## 1. Lane Sum

Change: unconditionally accumulate each loaded value and independently mark non-finite lanes invalid. Invalid/overflowed lanes still take the scalar fallback, so finite lanes preserve their original accumulation order and result.

- Focused parity suite: 17 passed, including NaN/Inf fallback cases.
- `lane_sum`: 53.889 -> 29.586 ms (-45.1%) over the profiling pass.
- Unprofiled `fsigma_clip`: 0.712 -> 0.582 ms/call (-18.3%); speedup 4.70x -> 5.43x.
- Output parity remained exact; hits remained 348 (1.133%).

## 2. Lane Thresholds

Change: cache the eight center values once per block, initialize thresholds for fallback lanes, and remove the per-neighbor validity branch. Invalid lanes' comparison counts are discarded and still use the scalar path.

- Focused parity suite: 17 passed, including NaN/Inf lanes.
- `lane_thresholds`: 51.700 -> 49.433 ms (-4.4%) from the baseline profile.
- Incremental unprofiled `fsigma_clip`: 0.582 -> 0.565 ms/call (-2.9%).
- Output parity remained exact; hits remained 348 (1.133%).

## 3. Lane Variance: Rejected One-Pass Trial

Trial: accumulate sum-of-squares with the lane sum, use `E[x^2] - mean^2`, and fall back near ill-conditioned variance or threshold boundaries.

- Exact parity tests passed, but the guarded trial regressed unprofiled time from 0.565 to 0.828 ms/call.
- The trial's `lane_variance` timer accidentally included the preceding lane-sum loop, so its reported variance and threshold totals are invalid and omitted here. The end-to-end unprofiled regression is valid.
- Rejected the one-pass formula because its precision guards and threshold-margin checks outweighed the saved traversal.

## 3b. Stable Variance Loop

Change: retained the original two-pass mean/variance arithmetic, initialized means for invalid lanes, and removed the validity branch from the variance accumulation loop. Invalid lanes still use the scalar fallback; valid lanes preserve the same operation order.

- Focused parity suite: 17 passed.
- Five unprofiled runs: `fsigma_clip` median 0.565 ms/call; `sigma_clip` median 3.158 ms/call; 5.59x.
- Compared with the preceding threshold-optimized build, the median stayed at 0.565 ms/call: no measurable end-to-end gain or regression.
- Correctly scoped final profile: `lane_sum` 18.622 ms, `lane_variance` 10.352 ms, `lane_thresholds` 50.888 ms over 300 instrumented calls. The threshold pass remains the largest target.
- Exact output parity and 348 hits (1.133%) were unchanged.

## Rust Feature-Subset Impact

Compared the requested workload against an upper-only C run using `sigma_lower=1e100` (same seed/input, size, sigma_upper, and maxiters):

- Two-sided: 348 hits; median 0.576 ms/call.
- Upper-only behavior: 165 hits; median 0.533 ms/call.
- 183 additional lower-tail hits; two-sided runtime was about 8.1% higher.

This timing difference includes the extra lower-tail hits and the affected neighborhoods rescanned in later iterations. It does **not** isolate the cost of the lower comparison itself, because the current C loop still evaluates both comparisons in the upper-only proxy. The direct instruction cost is one additional comparison and counter update per neighbor; a rough expectation is a few percent of total runtime, while hit propagation can add more depending on threshold and input distribution.

Other C features add no meaningful work in this benchmark: `exclude_center=False`, `fill=False`, finite generated input, and 2D only. Rust's finite-only filtering differs from C's NaN-only filter when infinities occur, but not for this generated data.

## Architecture-Specific Options

The active Python/extension ABI is macOS `arm64`; `fsigma_clip` currently builds with `-O3` and no architecture-specific flags. The Rust `row_avx2` path is x86-only; on this host the relevant SIMD target is ARM NEON/Advanced SIMD.

1. **Check and improve NEON vectorization first.** `lane_thresholds` is still the largest measured block (50.888 ms over 300 instrumented calls in the prior correctly scoped profile). Inspect Clang's vectorization remarks/assembly, then prototype NEON comparison masks and lane counters if the compiler is leaving scalar loops. Preserve strict `>`/`<`, NaN/Inf fallback, and tie behavior. Keep a portable scalar path for non-ARM builds.
2. **Reuse overlapping window data.** Adjacent 3x3 windows share six of nine samples. A row/tile kernel could reuse loads for sums, variance, and threshold counts, but adds complexity around candidate lists and finite-value fallbacks. Benchmark larger images too; setup overhead can outweigh gains on 160x192.
3. **Parallelize rows only for larger arrays.** The current C scan is serial, while Rust uses Rayon. A small thread pool or platform dispatch may help megapixel images, but likely costs more than it saves for this benchmark. Timing counters would also need per-thread accumulation to avoid races.
4. **Consider Accelerate for larger windows.** vDSP-style box reductions may help larger kernels, but API/setup overhead and exact population-variance/parity requirements make this lower priority than fused NEON or sliding-window reuse for 3x3.

ARM-specific kernels are tested below; other architecture options remain exploratory.

## 1024x1024 ARM64 Baseline

Workload: `--sigma=2.5 --window=3 --maxiters=5 --shape 1024 1024 --repeat=5 --profile-c`; active extension ABI is macOS arm64.

- Output parity: exact; 11,585 hits (1.105%).
- Unprofiled: `fsigma_clip` 19.499 ms/call; `sigma_clip` 144.277 ms/call; 7.40x.
- Profile over 15 calls: `lane_thresholds` 89.654 ms, `lane_sum` 33.266 ms, `lane_variance` 18.478 ms.
- `clip_total` was 350.862 ms instrumented (23.391 ms/call); use the unprofiled timing for performance comparisons.

## ARM NEON and Sliding-Load Trial

Added AArch64 NEON lane arithmetic/comparisons with a portable scalar fallback. On the 1024x1024 workload, exact parity held and unprofiled `fsigma_clip` improved from 19.499 to 14.880 ms/call (7.40x to 9.60x over `sigma_clip`).

A specialized sliding-load 3x3 NEON kernel then measured 16.475 ms/call median across three runs, slower than the simpler NEON path. It remains compiled out by default using `FSIGMA_CLIP_SLIDING_NEON=0`; the general NEON kernel is active.

Final repeated run with the general NEON path (`--repeat=10 --runs=3`):

- Median `fsigma_clip`: 15.164 ms/call; `sigma_clip`: 147.426 ms/call; 9.72x.
- Output parity remained exact; hit count remained 11,585 (1.105%).
- Relative to the scalar-lane baseline, `fsigma_clip` improved 22.2% (19.499 -> 15.164 ms/call).
- The NEON threshold profile block fell from 89.654 to 23.646 ms over 15 calls (-73.6%); sum and variance blocks changed less.
- Full suite: 251 passed.

The direct NEON path is retained for ARM64 3x3 interior blocks. The sliding-load specialization remains disabled; it added shuffle/setup work and lost to the simpler vector loop on this CPU. Other architectures continue to use the portable implementation.

## x86_64 AVX2

Added a runtime-dispatched AVX2 lane kernel for x86_64 GCC/Clang builds. It vectorizes neighborhood sums, stable variance accumulation, and threshold counts, while retaining the scalar path on CPUs without AVX2.

On an AMD EPYC 7262, the 1024x1024 3x3 benchmark (`sigma=2.5`, one pass, five timing samples, two calls per sample, three runs) preserved exact output parity and 11,329 hits (1.080%). Median unprofiled `fsigma_clip` time improved from 38.173 to 24.725 ms/call (35.2% faster).

## 3D Benchmark

Added `python -m ftoolss.fsigma_clip3.benchmark_fsigma_clip3` for parity-checked 3D comparisons. Default workload is 32x64x64 float64 with a 3x3x3 window; it supports `--shape DEPTH ROWS COLS`, `--window`, `--sigma`, `--maxiters`, `--dtype`, `--repeat`, `--number`, `--runs`, and `--seed`.

Smoke benchmark with `--repeat 3 --runs 2 --number 1`: exact parity, 410 hits (0.313%), median `sigma_clip` 21.889 ms/call, `fsigma_clip` 7.740 ms/call, 2.83x.

## 3D ARM64 NEON

Added an 8-voxel NEON block path for full interior 3x3x3 windows. It vectorizes neighborhood sums, stable variance accumulation, and both threshold counts; boundaries, non-finite neighborhoods, other window sizes, and candidate rescans retain the scalar path.

- Default 32x64x64 benchmark, 3x3x3, sigma=3, one pass: exact parity, 410 hits (0.313%).
- Scalar baseline: 7.684 ms/call median across two runs.
- NEON: 3.139 ms/call median across two runs, 2.45x faster than scalar and 7.07x faster than `sigma_clip`.
- Full suite: 262 passed; Pylance and diff checks clean.

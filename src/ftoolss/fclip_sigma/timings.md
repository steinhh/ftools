## Baseline

Workload: `--sigma=2.5 --window=3 --maxiters=5 --repeat=100 --profile-c`
Input: 160x192 float64, deterministic seed 42, 348 hits (1.133%).

- Output parity: exact.
- Unprofiled benchmark path: `fclip_sigma` 0.712 ms/call; `sigma_clip` 3.346 ms/call; 4.70x.
- C profile over 300 instrumented calls: `lane_sum` 53.889 ms, `lane_thresholds` 51.700 ms, `lane_variance` 10.472 ms.
- Instrumented `clip_total`: 255.439 ms, about 0.851 ms/call. Profile timers add overhead; nested operation totals overlap with `clip_total`.

The three lane operations are the optimization targets, in that order. Keep the unprofiled benchmark timings as the primary speed comparison and verify exact parity after each change.

## 1. Lane Sum

Change: unconditionally accumulate each loaded value and independently mark non-finite lanes invalid. Invalid/overflowed lanes still take the scalar fallback, so finite lanes preserve their original accumulation order and result.

- Focused parity suite: 17 passed, including NaN/Inf fallback cases.
- `lane_sum`: 53.889 -> 29.586 ms (-45.1%) over the profiling pass.
- Unprofiled `fclip_sigma`: 0.712 -> 0.582 ms/call (-18.3%); speedup 4.70x -> 5.43x.
- Output parity remained exact; hits remained 348 (1.133%).

## 2. Lane Thresholds

Change: cache the eight center values once per block, initialize thresholds for fallback lanes, and remove the per-neighbor validity branch. Invalid lanes' comparison counts are discarded and still use the scalar path.

- Focused parity suite: 17 passed, including NaN/Inf lanes.
- `lane_thresholds`: 51.700 -> 49.433 ms (-4.4%) from the baseline profile.
- Incremental unprofiled `fclip_sigma`: 0.582 -> 0.565 ms/call (-2.9%).
- Output parity remained exact; hits remained 348 (1.133%).

## 3. Lane Variance: Rejected One-Pass Trial

Trial: accumulate sum-of-squares with the lane sum, use `E[x^2] - mean^2`, and fall back near ill-conditioned variance or threshold boundaries.

- Exact parity tests passed, but the guarded trial regressed unprofiled time from 0.565 to 0.828 ms/call.
- The trial's `lane_variance` timer accidentally included the preceding lane-sum loop, so its reported variance and threshold totals are invalid and omitted here. The end-to-end unprofiled regression is valid.
- Rejected the one-pass formula because its precision guards and threshold-margin checks outweighed the saved traversal.

## 3b. Stable Variance Loop

Change: retained the original two-pass mean/variance arithmetic, initialized means for invalid lanes, and removed the validity branch from the variance accumulation loop. Invalid lanes still use the scalar fallback; valid lanes preserve the same operation order.

- Focused parity suite: 17 passed.
- Five unprofiled runs: `fclip_sigma` median 0.565 ms/call; `sigma_clip` median 3.158 ms/call; 5.59x.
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

#!/usr/bin/env python3
"""Compare 3D fsigma_clip performance with the sigma_clip reference.

Run from the repository root with:
    python -m ftoolss.fsigma_clip3.benchmark_fsigma_clip3
"""

import argparse
import time

import numpy as np

from ftoolss.fsigma_clip import fsigma_clip
from ftoolss.sigma_clip import sigma_clip


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape",
        type=int,
        nargs=3,
        default=(32, 64, 64),
        metavar=("DEPTH", "ROWS", "COLS"),
        help="volume dimensions (default: 32 64 64)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=3,
        help="cubic neighborhood width (must be positive and odd; default: 3)",
    )
    parser.add_argument("--sigma", type=float, default=3.0, help="clip threshold")
    parser.add_argument(
        "--maxiters", type=int, default=1, help="maximum clipping passes"
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float64",
        help="input volume dtype (default: float64)",
    )
    parser.add_argument("--repeat", type=int, default=5, help="timing samples/run")
    parser.add_argument("--number", type=int, default=3, help="calls per timing sample")
    parser.add_argument("--runs", type=int, default=1, help="complete benchmark runs")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()
    if any(dimension <= 0 for dimension in args.shape):
        parser.error("shape dimensions must be positive")
    if args.window <= 0 or args.window % 2 == 0:
        parser.error("window must be a positive odd integer")
    if args.maxiters <= 0 or args.repeat <= 0 or args.number <= 0 or args.runs <= 0:
        parser.error("maxiters, repeat, number, and runs must be positive")
    return args


def _make_volume(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    volume = rng.normal(100.0, 8.0, size=shape).astype(dtype)
    outlier_count = max(1, volume.size // 1000)
    outlier_indices = rng.choice(volume.size, size=outlier_count, replace=False)
    signs = rng.choice((-1.0, 1.0), size=outlier_count)
    volume.flat[outlier_indices] += signs * 60.0
    return volume


def _time_calls(function, volume, size, sigma, maxiters, repeat, number):
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        for _ in range(number):
            function(volume, size, sigma=sigma, maxiters=maxiters)
        samples.append((time.perf_counter() - start) / number)
    return float(np.median(samples))


def _benchmark_once(volume, size, args):
    reference = sigma_clip(volume, size, sigma=args.sigma, maxiters=args.maxiters)
    optimized = fsigma_clip(volume, size, sigma=args.sigma, maxiters=args.maxiters)
    np.testing.assert_array_equal(optimized, reference)
    hit_count = np.count_nonzero(np.isnan(reference) & np.isfinite(volume))
    hit_percentage = 100.0 * hit_count / volume.size

    sigma_clip(volume, size, sigma=args.sigma, maxiters=args.maxiters)
    fsigma_clip(volume, size, sigma=args.sigma, maxiters=args.maxiters)
    reference_seconds = _time_calls(
        sigma_clip, volume, size, args.sigma, args.maxiters, args.repeat, args.number
    )
    optimized_seconds = _time_calls(
        fsigma_clip, volume, size, args.sigma, args.maxiters, args.repeat, args.number
    )
    return reference_seconds, optimized_seconds, hit_count, hit_percentage


def main():
    args = _parse_args()
    volume = _make_volume(tuple(args.shape), np.dtype(args.dtype), args.seed)
    size = (args.window,) * 3

    print(f"Volume: {args.shape[0]}x{args.shape[1]}x{args.shape[2]} {args.dtype}")
    print(
        f"Window: {args.window}x{args.window}x{args.window}; "
        f"sigma={args.sigma}; maxiters={args.maxiters}"
    )
    print(
        f"Runs: {args.runs}; timing samples/run: {args.repeat}; calls/sample: {args.number}"
    )
    reference_times = []
    optimized_times = []
    for run in range(args.runs):
        reference_seconds, optimized_seconds, hit_count, hit_percentage = (
            _benchmark_once(volume, size, args)
        )
        reference_times.append(reference_seconds)
        optimized_times.append(optimized_seconds)
        print(f"Run {run + 1}/{args.runs}: output parity exact")
        print(f"  Hits:          {hit_count} ({hit_percentage:.3f}% of voxels)")
        print(f"  sigma_clip:   {reference_seconds * 1e3:.3f} ms/call")
        print(f"  fsigma_clip:  {optimized_seconds * 1e3:.3f} ms/call")
        print(f"  Speedup:      {reference_seconds / optimized_seconds:.2f}x")

    median_reference = float(np.median(reference_times))
    median_optimized = float(np.median(optimized_times))
    print("Median across runs:")
    print(f"  sigma_clip:  {median_reference * 1e3:.3f} ms/call")
    print(f"  fsigma_clip: {median_optimized * 1e3:.3f} ms/call")
    print(f"  Speedup:     {median_reference / median_optimized:.2f}x")


if __name__ == "__main__":
    main()

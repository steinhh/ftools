#!/usr/bin/env python3
"""Compare fclip_sigma performance with the sigma_clip reference.

Run from the repository root with:
    python -m ftoolss.fclip_sigma.benchmark_fclip_sigma
"""

import argparse
import time

import numpy as np

from ftoolss.fclip_sigma import fclip_sigma
from ftoolss.sigma_clip import sigma_clip


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape",
        type=int,
        nargs=2,
        default=(160, 192),
        metavar=("ROWS", "COLS"),
        help="image dimensions (default: 160 192)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=5,
        help="square neighborhood width (must be positive and odd; default: 5)",
    )
    parser.add_argument("--sigma", type=float, default=3.0, help="clip threshold")
    parser.add_argument(
        "--maxiters", type=int, default=1, help="maximum clipping passes"
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float64",
        help="input image dtype (default: float64)",
    )
    parser.add_argument(
        "--repeat", type=int, default=5, help="number of timing samples"
    )
    parser.add_argument(
        "--number",
        type=int,
        default=3,
        help="calls per timing sample (default: 3)",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()
    if any(dimension <= 0 for dimension in args.shape):
        parser.error("shape dimensions must be positive")
    if args.window <= 0 or args.window % 2 == 0:
        parser.error("window must be a positive odd integer")
    if args.maxiters <= 0 or args.repeat <= 0 or args.number <= 0:
        parser.error("maxiters, repeat, and number must be positive")
    return args


def _make_image(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    image = rng.normal(100.0, 8.0, size=shape).astype(dtype)
    outlier_count = max(1, image.size // 1000)
    outlier_indices = rng.choice(image.size, size=outlier_count, replace=False)
    signs = rng.choice((-1.0, 1.0), size=outlier_count)
    image.flat[outlier_indices] += signs * 60.0
    return image


def _time_calls(function, image, size, sigma, maxiters, repeat, number):
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        for _ in range(number):
            function(image, size, sigma=sigma, maxiters=maxiters)
        samples.append((time.perf_counter() - start) / number)
    return float(np.median(samples))


def main():
    args = _parse_args()
    dtype = np.dtype(args.dtype)
    image = _make_image(tuple(args.shape), dtype, args.seed)
    size = (args.window, args.window)

    reference = sigma_clip(image, size, sigma=args.sigma, maxiters=args.maxiters)
    optimized = fclip_sigma(image, size, sigma=args.sigma, maxiters=args.maxiters)
    np.testing.assert_array_equal(optimized, reference)
    hit_count = np.count_nonzero(np.isnan(reference) & np.isfinite(image))
    hit_percentage = 100.0 * hit_count / image.size

    sigma_clip(image, size, sigma=args.sigma, maxiters=args.maxiters)
    fclip_sigma(image, size, sigma=args.sigma, maxiters=args.maxiters)
    reference_seconds = _time_calls(
        sigma_clip, image, size, args.sigma, args.maxiters, args.repeat, args.number
    )
    optimized_seconds = _time_calls(
        fclip_sigma, image, size, args.sigma, args.maxiters, args.repeat, args.number
    )

    print(f"Image: {args.shape[0]}x{args.shape[1]} {args.dtype}")
    print(
        f"Window: {args.window}x{args.window}; sigma={args.sigma}; maxiters={args.maxiters}"
    )
    print("Output parity: exact")
    print(f"Hits:         {hit_count} ({hit_percentage:.3f}% of pixels)")
    print(f"sigma_clip:  {reference_seconds * 1e3:.3f} ms/call")
    print(f"fclip_sigma: {optimized_seconds * 1e3:.3f} ms/call")
    print(f"Speedup:     {reference_seconds / optimized_seconds:.2f}x")


if __name__ == "__main__":
    main()

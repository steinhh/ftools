"""ftoolss.fsigma package loader.

Locate the pre-built `fsigma` extension in the repository and load it.
Expose `fsigma` at package level for `from ftoolss import fsigma` imports.
"""

from __future__ import annotations

import os

from .._extension_loader import load_extension

try:
    from . import _fsigma_ext as _ext  # type: ignore
except Exception:
    _HERE = os.path.dirname(__file__)
    repo_root = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))

    _ext = load_extension("fsigma_ext", (_HERE, os.path.join(repo_root, "fsigma")))

try:
    _c_fsigma = _ext.fsigma  # type: ignore[attr-defined]
except Exception as exc:  # pragma: no cover - defensive
    raise ImportError(
        "Loaded fsigma extension but could not find 'fsigma' symbol"
    ) from exc


def fsigma(input_array, xsize: int, ysize: int, exclude_center: int = 0):
    """Compute local population sigma and return the output array.

    Signature: fsigma(input_array, xsize, ysize, exclude_center=0) -> numpy.ndarray

    Parameters:
    - xsize, ysize: Full window sizes (must be odd numbers)
    - exclude_center: Whether to exclude the center pixel from the calculation (default: 0)

    The input will be coerced to float64; the returned array is float64.
    """
    import numpy as _np

    if xsize is None or ysize is None:
        raise TypeError("fsigma requires xsize and ysize parameters")

    # Convert to integers and validate
    xsize = int(xsize)
    ysize = int(ysize)

    # Check that xsize and ysize are odd numbers
    if xsize % 2 == 0:
        raise ValueError(f"xsize must be an odd number, got {xsize}")
    if ysize % 2 == 0:
        raise ValueError(f"ysize must be an odd number, got {ysize}")

    # Check that sizes are positive
    if xsize <= 0:
        raise ValueError(f"xsize must be positive, got {xsize}")
    if ysize <= 0:
        raise ValueError(f"ysize must be positive, got {ysize}")

    arr = _np.asarray(input_array, dtype=_np.float64)
    out = _np.empty_like(arr, dtype=_np.float64)
    _c_fsigma(arr, out, xsize, ysize, int(exclude_center))
    return out


__all__ = ["fsigma"]

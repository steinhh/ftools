"""Shared window-size validation for sigma-clipping entry points."""

import numpy as np


def normalize_clip_window(size, ndim):
    if ndim not in (2, 3):
        raise ValueError("fsigma_clip supports only 2D and 3D arrays")
    if isinstance(size, np.ndarray):
        size = tuple(size.tolist())
    if not isinstance(size, tuple):
        size = (size,) * ndim
    if len(size) != ndim:
        raise ValueError(f"size must contain {ndim} window dimensions")

    names = ("xsize", "ysize", "zsize")
    normalized = tuple(int(value) for value in size)
    for name, value in zip(names, normalized):
        if value <= 0 or value % 2 == 0:
            raise ValueError(f"{name} must be a positive odd number, got {value}")
    return normalized

"""Fast 2D sigma clipping using a median-majority shortcut."""

import numpy as np

from .fsigma_clip_ext import clip_image as _clip_image


def _normalize_size(size, ndim):
    if isinstance(size, np.ndarray):
        size = tuple(size.tolist())
    if type(size) is not tuple:
        size = (size,) * ndim
    if ndim != 2:
        raise ValueError("fsigma_clip supports only 2-dimensional arrays")
    if len(size) != 2:
        raise ValueError("size must contain two window dimensions for 2D input")

    xsize, ysize = (int(value) for value in size)
    for name, value in (("xsize", xsize), ("ysize", ysize)):
        if value <= 0 or value % 2 == 0:
            raise ValueError(f"{name} must be a positive odd number, got {value}")
    return xsize, ysize


def fsigma_clip(
    data,
    size,
    *,
    sigma=3,
    sigma_lower=None,
    sigma_upper=None,
    maxiters=5,
    exclude_center=False,
    fill=False,
):
    """Apply iterative sigma clipping to a 2D array."""
    input_array = np.asarray(data)
    xsize, ysize = _normalize_size(size, input_array.ndim)

    sigma_lower = sigma_lower or sigma
    sigma_upper = sigma_upper or sigma
    maxiters = maxiters or np.inf
    lower_value = float(sigma_lower)
    upper_value = float(sigma_upper)
    exclude_value = int(exclude_center)
    return _clip_image(
        input_array,
        xsize,
        ysize,
        lower_value,
        upper_value,
        float(maxiters),
        exclude_value,
        bool(fill),
    )


__all__ = ["fsigma_clip"]

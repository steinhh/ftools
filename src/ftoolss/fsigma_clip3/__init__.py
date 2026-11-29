"""3D C extension wrapper for iterative sigma clipping."""

import numpy as np

from .fsigma_clip3_ext import clip_image3 as _clip_image3


def fsigma_clip3(
    data,
    size,
    *,
    sigma=3,
    sigma_lower=None,
    sigma_upper=None,
    maxiters: float = 5,
    exclude_center=False,
    fill=False,
):
    """Apply iterative sigma clipping to a 3D array."""
    from .._clip_window import normalize_clip_window

    input_array = np.asarray(data)
    if input_array.ndim != 3:
        raise ValueError(f"Input array must be 3-dimensional, got {input_array.ndim}D")
    xsize, ysize, zsize = normalize_clip_window(size, input_array.ndim)
    sigma_lower = sigma_lower or sigma
    sigma_upper = sigma_upper or sigma
    maxiters = maxiters or np.inf
    return _clip_image3(
        input_array,
        xsize,
        ysize,
        zsize,
        float(sigma_lower),
        float(sigma_upper),
        float(maxiters),
        int(exclude_center),
        bool(fill),
    )


__all__ = ["fsigma_clip3"]

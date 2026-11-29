"""Fast 2D sigma clipping using a median-majority shortcut."""

import numpy as np

from .fclip_sigma_ext import clip_pass as _clip_pass
from .fclip_sigma_ext import median_map as _median_map


def _normalize_size(size, ndim):
    if isinstance(size, np.ndarray):
        size = tuple(size.tolist())
    if type(size) is not tuple:
        size = (size,) * ndim
    if ndim != 2:
        raise ValueError("fclip_sigma supports only 2-dimensional arrays")
    if len(size) != 2:
        raise ValueError("size must contain two window dimensions for 2D input")

    xsize, ysize = (int(value) for value in size)
    for name, value in (("xsize", xsize), ("ysize", ysize)):
        if value <= 0 or value % 2 == 0:
            raise ValueError(f"{name} must be a positive odd number, got {value}")
    return xsize, ysize


def _fill_nan_values(output, median, xsize, ysize, exclude_center):
    nan = np.isnan(output)
    output[nan] = median[nan]
    while np.any(np.isnan(output)):
        image = np.ascontiguousarray(output, dtype=np.float64)
        median = _median_map(image, xsize, ysize, exclude_center)
        nan = np.isnan(output)
        output[nan] = median[nan]
    return output


def fclip_sigma(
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
    output = np.copy(data)
    xsize, ysize = _normalize_size(size, output.ndim)

    sigma_lower = sigma_lower or sigma
    sigma_upper = sigma_upper or sigma
    maxiters = maxiters or np.inf
    lower_value = float(sigma_lower)
    upper_value = float(sigma_upper)
    exclude_value = int(exclude_center)
    image = np.ascontiguousarray(output, dtype=np.float64)
    nchanged = 1
    iteration = 0
    median = None

    while nchanged != 0 and iteration < maxiters:
        iteration += 1
        mask, median = _clip_pass(
            image,
            xsize,
            ysize,
            lower_value,
            upper_value,
            exclude_value,
            bool(fill),
        )
        nchanged = int(np.count_nonzero(mask))
        output[mask] = np.nan
        image[mask] = np.nan

    if fill:
        if median is None:
            raise UnboundLocalError(
                "local variable 'median' referenced before assignment"
            )
        output = _fill_nan_values(output, median, xsize, ysize, exclude_value)

    return output


__all__ = ["fclip_sigma"]

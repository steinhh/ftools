"""Fast 2D sigma clipping using a median-majority shortcut."""

import numpy as np

from .._clip_window import normalize_clip_window
from .fsigma_clip_ext import clip_image as _clip_image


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
    """Apply iterative sigma clipping to a 2D image or 3D cube."""
    input_array = np.asarray(data)
    window = normalize_clip_window(size, input_array.ndim)

    sigma_lower = sigma_lower or sigma
    sigma_upper = sigma_upper or sigma
    maxiters = maxiters or np.inf
    lower_value = float(sigma_lower)
    upper_value = float(sigma_upper)
    exclude_value = int(exclude_center)
    if input_array.ndim == 2:
        return _clip_image(
            input_array,
            window[0],
            window[1],
            lower_value,
            upper_value,
            float(maxiters),
            exclude_value,
            bool(fill),
        )

    from ..fsigma_clip3 import fsigma_clip3

    return fsigma_clip3(
        input_array,
        window,
        sigma_lower=lower_value,
        sigma_upper=upper_value,
        maxiters=float(maxiters),
        exclude_center=bool(exclude_value),
        fill=fill,
    )


__all__ = ["fsigma_clip"]

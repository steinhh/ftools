"""Parity tests for 3D sigma clipping and common dimensional dispatch."""

import numpy as np
import pytest

from ftoolss import fsigma_clip as fsigma_clip_dispatch
from ftoolss.fsigma_clip3 import fsigma_clip3
from ftoolss.sigma_clip import sigma_clip


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("exclude_center", [False, True])
@pytest.mark.parametrize("fill", [False, True])
def test_3d_clip_matches_reference(dtype, exclude_center, fill):
    rng = np.random.default_rng(42)
    data = rng.normal(100, 8, size=(7, 9, 11)).astype(dtype)
    data[2, 3, 4] = 300
    data[5, 6, 8] = -100
    data[0, 0, 0] = np.nan
    data[1, 4, 7] = np.nan
    kwargs = {
        "sigma": 3,
        "sigma_lower": 2,
        "sigma_upper": 1.5,
        "maxiters": 4,
        "exclude_center": exclude_center,
        "fill": fill,
    }

    expected = sigma_clip(data, (3, 3, 3), **kwargs)
    via_common = fsigma_clip_dispatch(data, (3, 3, 3), **kwargs)
    direct = fsigma_clip3(data, (3, 3, 3), **kwargs)
    np.testing.assert_array_equal(via_common, expected)
    np.testing.assert_array_equal(direct, expected)
    assert via_common.dtype == expected.dtype


def test_3d_array_size_and_edge_ties_match_reference():
    data = np.array(
        [
            [[10.0, 0.0], [0.0, 1.0]],
            [[0.0, 2.0], [3.0, 4.0]],
        ]
    )
    kwargs = {
        "sigma_lower": 100,
        "sigma_upper": 9 / np.std(data),
        "maxiters": 2,
    }
    expected = sigma_clip(data, (3, 3, 3), **kwargs)
    np.testing.assert_array_equal(
        fsigma_clip_dispatch(data, np.array([3, 3, 3]), **kwargs), expected
    )
    np.testing.assert_array_equal(fsigma_clip3(data, 3, **kwargs), expected)


def test_direct_3d_entry_rejects_non_3d_input():
    with pytest.raises(ValueError, match="3-dimensional"):
        fsigma_clip3(np.ones((4, 5)), (3, 3, 3))

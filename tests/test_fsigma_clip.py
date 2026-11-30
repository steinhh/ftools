"""Parity tests for the optimized 2D sigma-clipping routine."""

import numpy as np
import pytest

from ftoolss.fsigma_clip import fsigma_clip, fsigma_clip_ext
from ftoolss.sigma_clip import sigma_clip


def assert_matches_reference(data, size, **kwargs):
    expected = sigma_clip(data, size, **kwargs)
    actual = fsigma_clip(data, size, **kwargs)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("exclude_center", [False, True, 2])
def test_random_outliers_match_for_both_tails_and_iterations(dtype, exclude_center):
    rng = np.random.default_rng(42)
    data = rng.normal(100, 8, size=(13, 17)).astype(dtype)
    data[2, 4] = 250
    data[8, 11] = -40
    data[0, 3] = np.nan
    data[5, 7] = np.nan

    assert_matches_reference(
        data,
        (3, 5),
        sigma=3,
        sigma_lower=2,
        sigma_upper=1.5,
        maxiters=5,
        exclude_center=exclude_center,
    )


def test_even_neighborhood_tie_uses_exact_median():
    data = np.array([[10.0, 0.0], [0.0, 1.0]])
    local_stddev = np.std(data)
    assert_matches_reference(
        data,
        (3, 3),
        sigma_lower=100,
        sigma_upper=9.0 / local_stddev,
        maxiters=1,
    )


def test_lane_even_neighborhood_tie_uses_exact_median():
    data = np.full((3, 16), 3.5)
    data[0, 3:6] = [0.0, 1.0, 2.0]
    data[1, 3:6] = [3.0, 10.0, 4.0]
    data[2, 3:6] = [5.0, 6.0, 7.0]
    kwargs = {
        "sigma_lower": 100,
        "sigma_upper": 6.25 / np.std(np.arange(8, dtype=np.float64)),
        "maxiters": 1,
        "exclude_center": 2,
    }
    assert_matches_reference(data, (3, 3), **kwargs)
    assert np.isnan(fsigma_clip(data, (3, 3), **kwargs)[1, 4])


@pytest.mark.parametrize("exclude_center", [False, True])
def test_vector_lanes_with_nonfinite_neighbors_match_reference(exclude_center):
    rng = np.random.default_rng(23)
    data = rng.normal(100, 8, size=(17, 25))
    data[4, 3] = np.nan
    data[5, 12] = np.inf
    data[6, 18] = -np.inf

    assert_matches_reference(
        data,
        (3, 3),
        sigma_lower=2,
        sigma_upper=1.5,
        maxiters=3,
        exclude_center=exclude_center,
    )


@pytest.mark.parametrize("exclude_center", [False, True])
@pytest.mark.parametrize("fill", [False, True])
def test_nan_inf_edges_and_fill_match(exclude_center, fill):
    data = np.array(
        [
            [np.nan, 2.0, 2.0, 2.0],
            [2.0, 90.0, 2.0, 2.0],
            [2.0, 2.0, np.inf, 2.0],
        ]
    )
    assert_matches_reference(
        data,
        (3, 3),
        sigma=1.5,
        maxiters=3,
        exclude_center=exclude_center,
        fill=fill,
    )


def test_size_array_and_one_by_one_window_match():
    data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert_matches_reference(data, np.array([1, 1]), maxiters=2, fill=True)


def test_integer_assignment_behavior_matches_sigma_clip():
    data = np.ones((3, 3), dtype=np.int64)
    with pytest.raises(ValueError):
        sigma_clip(data, (3, 3), sigma=2, maxiters=1)
    with pytest.raises(ValueError):
        fsigma_clip(data, (3, 3), sigma=2, maxiters=1)


@pytest.mark.parametrize("shape", [(10,), (2, 3, 4, 5)])
def test_only_two_or_three_dimensional_input_is_supported(shape):
    with pytest.raises(ValueError, match="2D and 3D"):
        fsigma_clip(np.ones(shape), 3)


def test_many_iterations_and_fill_are_owned_by_extension():
    rng = np.random.default_rng(17)
    data = rng.normal(100, 8, size=(24, 31)).astype(np.float32)
    data[8, 12] = 300
    data[17, 21] = -100
    data[0, 0] = np.nan
    assert_matches_reference(data, (3, 3), sigma=2, maxiters=5, fill=True)


def test_c_operation_timings_can_be_reset_and_read():
    if not hasattr(fsigma_clip_ext, "reset_timings"):
        pytest.skip("C operation timing is disabled in this extension build")
    data = np.random.default_rng(11).normal(size=(12, 24))
    fsigma_clip_ext.reset_timings()
    fsigma_clip(data, (3, 3), sigma=100, maxiters=1)
    timings = fsigma_clip_ext.get_timings()

    assert timings["clip_total"][0] >= 0
    assert timings["clip_total"][1] == 1
    assert timings["sample_collection"][1] > 0
    assert timings["lane_thresholds"][1] > 0

    fsigma_clip_ext.reset_timings()
    cleared = fsigma_clip_ext.get_timings()
    assert all(seconds == 0 and calls == 0 for seconds, calls in cleared.values())

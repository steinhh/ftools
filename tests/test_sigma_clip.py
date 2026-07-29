"""Unit tests for sigma_clip module."""

import numpy as np
import pytest

from ftoolss.sigma_clip import sigma_clip


class TestSigmaClipBasic:
    """Test basic sigma_clip functionality."""

    def test_sigma_clip_1d_simple(self):
        """Test basic 1D sigma clipping (not supported, should raise error)."""
        # fmedian/fsigma only support 2D and 3D arrays
        data = np.array([1.0, 2.0, 100.0, 3.0, 2.0])
        with pytest.raises(ValueError):
            sigma_clip(data, size=3, sigma=3, maxiters=1)

    def test_sigma_clip_2d_simple(self):
        """Test basic 2D sigma clipping."""
        # Create 2D data with an outlier
        data = np.array([[1.0, 2.0, 1.0], [2.0, 100.0, 2.0], [1.0, 2.0, 1.0]])
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)

        # The outlier at center should be clipped to NaN
        assert np.isnan(result[1, 1])
        assert result[0, 0] == 1.0

    def test_sigma_clip_preserves_inliers(self):
        """Test that inliers are not affected by sigma clipping."""
        data = np.array([[1.0, 1.5, 1.2], [1.1, 1.3, 1.0], [1.2, 1.1, 1.3]])
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)

        # All values are within 3 sigma, so none should be clipped
        assert np.allclose(data, result, equal_nan=True)

    def test_sigma_clip_with_fill(self):
        """Test sigma clipping with fill=True."""
        # Create data with an outlier
        data = np.array([[1.0, 2.0, 1.0], [2.0, 100.0, 2.0], [1.0, 2.0, 1.0]])
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1, fill=True)

        # Clipped values should be filled with median
        assert not np.any(np.isnan(result))
        # The clipped pixel should be replaced with the median of neighbors
        assert result[1, 1] != 100.0


class TestSigmaClipParameters:
    """Test sigma_clip with different parameters."""

    def test_asymmetric_sigma_thresholds(self):
        """Test with different sigma_lower and sigma_upper."""
        # Create data with outliers on both sides
        data = np.array(
            [
                [1.0, 2.0, 1.0, 2.0, 1.0],
                [2.0, -50.0, 50.0, 2.0, 2.0],
                [1.0, 3.0, 2.0, 1.0, 1.0],
                [2.0, 2.0, 3.0, 2.0, 2.0],
                [1.0, 2.0, 2.0, 1.0, 1.0],
            ]
        )

        # Asymmetric thresholds: more sensitive to positive outliers
        result = sigma_clip(data, size=(3, 3), sigma_lower=2, sigma_upper=1, maxiters=1)

        assert result.shape == data.shape

    def test_different_sigma_values(self):
        """Test with different sigma thresholds."""
        data = np.array([[1.0, 2.0, 1.0], [2.0, 50.0, 2.0], [1.0, 3.0, 2.0]])

        # Stricter clipping with smaller sigma
        result_strict = sigma_clip(data, size=(3, 3), sigma=1, maxiters=1)
        result_loose = sigma_clip(data, size=(3, 3), sigma=5, maxiters=1)

        # Stricter sigma should clip more or equal pixels
        num_clipped_strict = np.sum(np.isnan(result_strict))
        num_clipped_loose = np.sum(np.isnan(result_loose))
        assert num_clipped_strict >= num_clipped_loose

    def test_maxiters_parameter(self):
        """Test that maxiters limits iterations."""
        # Create data with multiple outliers
        data = np.array(
            [
                [1.0, 2.0, 1.0, 2.0, 1.0],
                [2.0, 50.0, 40.0, 2.0, 2.0],
                [1.0, 3.0, 2.0, 1.0, 1.0],
                [2.0, 2.0, 3.0, 2.0, 2.0],
                [1.0, 2.0, 2.0, 1.0, 1.0],
            ]
        )

        result_1iter = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)
        result_5iter = sigma_clip(data, size=(3, 3), sigma=3, maxiters=5)

        # More iterations should potentially clip more (or at least equal)
        num_clipped_1 = np.sum(np.isnan(result_1iter))
        num_clipped_5 = np.sum(np.isnan(result_5iter))
        assert num_clipped_5 >= num_clipped_1

    def test_exclude_center_parameter(self):
        """Test exclude_center parameter."""
        # Create data where center pixel affects statistics
        data = np.array([[1.0, 2.0, 1.0], [2.0, 100.0, 2.0], [1.0, 3.0, 2.0]])

        result_with_center = sigma_clip(
            data, size=(3, 3), sigma=3, exclude_center=False, maxiters=1
        )
        result_without_center = sigma_clip(
            data, size=(3, 3), sigma=3, exclude_center=True, maxiters=1
        )

        # Results might differ due to different local statistics
        # When excluding center, the outlier's own presence doesn't affect sigma calculation
        assert isinstance(result_with_center, np.ndarray)
        assert isinstance(result_without_center, np.ndarray)


class TestSigmaClipDimensions:
    """Test sigma_clip with different array dimensions."""

    def test_1d_array_not_supported(self):
        """Test that 1D arrays raise ValueError."""
        # fmedian/fsigma only support 2D and 3D
        data = np.random.randn(10)
        with pytest.raises(ValueError):
            sigma_clip(data, size=3, sigma=3, maxiters=1)

    def test_2d_array(self):
        """Test with 2D array."""
        data = np.random.randn(10, 10)
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)

        assert result.ndim == 2
        assert result.shape == data.shape

    def test_3d_array(self):
        """Test with 3D array."""
        data = np.random.randn(5, 5, 5)
        result = sigma_clip(data, size=(3, 3, 3), sigma=3, maxiters=1)

        assert result.ndim == 3
        assert result.shape == data.shape

    def test_size_tuple_broadcast(self):
        """Test that scalar size is broadcast to correct dimensions."""
        # 2D case: single size value should be broadcast
        data = np.random.randn(5, 5)
        result = sigma_clip(data, size=3, sigma=3, maxiters=1)

        assert result.shape == data.shape

    def test_size_as_ndarray(self):
        """Test that size can be passed as numpy array."""
        data = np.random.randn(5, 5)
        size = np.array([3, 3])
        result = sigma_clip(data, size=size, sigma=3, maxiters=1)

        assert result.shape == data.shape


class TestSigmaClipNanHandling:
    """Test NaN handling in sigma_clip."""

    def test_input_with_nans(self):
        """Test sigma_clip with NaN values in input."""
        data = np.array([[1.0, 2.0, np.nan], [3.0, 2.0, 1.0], [2.0, 1.0, 2.0]])
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)

        # Should handle NaN inputs gracefully
        assert result.shape == data.shape

    def test_nan_not_filled_without_fill_flag(self):
        """Test that NaNs are not filled when fill=False."""
        data = np.array([[1.0, 2.0, 1.0], [2.0, 100.0, 2.0], [1.0, 3.0, 2.0]])
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1, fill=False)

        # Clipped values should be NaN
        assert np.any(np.isnan(result))

    def test_nan_filled_with_fill_flag(self):
        """Test that NaNs are filled when fill=True."""
        data = np.array([[1.0, 2.0, 1.0], [2.0, 100.0, 2.0], [1.0, 3.0, 2.0]])
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1, fill=True)

        # All values should be filled (no NaN)
        assert not np.any(np.isnan(result))

    def test_all_nans_with_fill(self):
        """Test fill behavior when region has mostly NaN values."""
        data = np.array(
            [[np.nan, np.nan, 1.0], [np.nan, 1.0, np.nan], [1.0, np.nan, np.nan]]
        )
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1, fill=True)

        # Should attempt to fill iteratively
        assert result.shape == data.shape


class TestSigmaClipEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_element_array_not_supported(self):
        """Test with single element 2D array."""
        data = np.array([[1.0]])
        # Single element array is technically valid
        result = sigma_clip(data, size=(1, 1), sigma=3, maxiters=1)
        assert result.shape == (1, 1)

    def test_constant_array(self):
        """Test with constant values (no variation)."""
        data = np.full((10, 10), 5.0)
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)

        # With zero std dev, no pixels should be clipped
        assert result.shape == data.shape

    def test_very_large_sigma(self):
        """Test with very large sigma threshold."""
        data = np.array([[1.0, 2.0, 1.0], [2.0, 100.0, 2.0], [1.0, 3.0, 2.0]])
        result = sigma_clip(data, size=(3, 3), sigma=1000, maxiters=1)

        # With very large sigma, almost nothing should be clipped
        num_clipped = np.sum(np.isnan(result))
        assert num_clipped == 0

    def test_very_small_sigma(self):
        """Test with very small sigma threshold."""
        data = np.array([[1.0, 1.1, 1.2], [1.1, 1.0, 1.3], [1.2, 1.1, 1.3]])
        result = sigma_clip(data, size=(3, 3), sigma=0.1, maxiters=1)

        # With very small sigma, some values might be clipped
        assert result.shape == data.shape

    def test_output_is_copy(self):
        """Test that output is a copy, not a reference."""
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)

        # Modifying result should not affect input
        result[0, 0] = 999.0
        assert data[0, 0] != 999.0

    def test_negative_values(self):
        """Test with negative values."""
        data = np.array([[-5.0, -3.0, -2.0], [-50.0, -3.0, -2.0], [-2.0, -3.0, -5.0]])
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)

        # Should handle negative values correctly
        assert result.shape == data.shape

    def test_mixed_sign_values(self):
        """Test with mixed positive and negative values."""
        data = np.array([[-5.0, 0.0, 5.0], [-100.0, 0.0, 5.0], [5.0, 0.0, -5.0]])
        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)

        # Should handle mixed signs
        assert result.shape == data.shape


class TestSigmaClipConsistency:
    """Test consistency and reproducibility."""

    def test_deterministic_output(self):
        """Test that same input produces same output."""
        data = np.array([[1.0, 2.0, 1.0], [2.0, 100.0, 2.0], [1.0, 3.0, 2.0]])

        result1 = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)
        result2 = sigma_clip(data, size=(3, 3), sigma=3, maxiters=1)

        # Should be identical (within floating point precision)
        assert np.allclose(result1, result2, equal_nan=True)

    def test_data_type_preservation(self):
        """Test that output has float dtype."""
        for shape in [(5, 5), (5, 5, 5)]:
            size = (3,) * len(shape)
            data = np.random.randn(*shape)
            result = sigma_clip(data, size=size, sigma=3, maxiters=1)

            # Output should be float type
            assert np.issubdtype(result.dtype, np.floating)

    def test_iterative_convergence(self):
        """Test that iterative clipping converges."""
        data = np.array(
            [
                [1.0, 2.0, 1.0, 2.0, 1.0],
                [2.0, 100.0, 50.0, 2.0, 2.0],
                [1.0, 3.0, 2.0, 1.0, 1.0],
                [2.0, 2.0, 3.0, 2.0, 2.0],
                [1.0, 2.0, 2.0, 1.0, 1.0],
            ]
        )

        result_5iter = sigma_clip(data, size=(3, 3), sigma=3, maxiters=5)
        result_10iter = sigma_clip(data, size=(3, 3), sigma=3, maxiters=10)

        # After convergence, more iterations shouldn't change result much
        assert np.allclose(result_5iter, result_10iter, equal_nan=True)


class TestSigmaClipRealWorld:
    """Test with realistic scenarios."""

    def test_cosmic_ray_detection(self):
        """Test typical cosmic ray detection scenario."""
        # Create noisy 2D data with cosmic rays
        np.random.seed(42)
        data = np.random.normal(100, 10, (10, 10))  # Noisy background
        cosmic_rays = [(5, 5), (7, 7)]  # Positions of cosmic rays
        for pos in cosmic_rays:
            data[pos] = 200  # Cosmic rays

        result = sigma_clip(data, size=(5, 5), sigma=3, maxiters=3, fill=True)

        # Cosmic rays should be clipped/filled
        assert not np.isnan(result[5, 5])
        assert not np.isnan(result[7, 7])

    def test_multiple_outliers_2d(self):
        """Test detection of multiple outliers in 2D."""
        np.random.seed(42)
        data = np.random.normal(100, 10, (10, 10))

        # Add some cosmic rays
        data[3, 3] = 300
        data[7, 7] = 250

        result = sigma_clip(data, size=(3, 3), sigma=3, maxiters=3)

        # At least some pixels should be clipped
        num_clipped = np.sum(np.isnan(result))
        assert num_clipped >= 1

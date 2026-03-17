import numpy as np
import pytest

from lottery_ai.utils.math_utils import normalize, softmax
from joker_ai.utils.math_utils import normalize as jk_normalize, softmax as jk_softmax


class TestNormalize:
    def test_basic_range(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = normalize(arr)
        assert result.min() == pytest.approx(0.0)
        assert result.max() == pytest.approx(1.0)

    def test_all_equal(self):
        arr = np.array([5.0, 5.0, 5.0])
        result = normalize(arr)
        assert np.allclose(result, 1.0 / 3.0)

    def test_single_element(self):
        arr = np.array([42.0])
        result = normalize(arr)
        assert result[0] == pytest.approx(1.0)

    def test_negative_values(self):
        arr = np.array([-10.0, 0.0, 10.0])
        result = normalize(arr)
        assert result[0] == pytest.approx(0.0)
        assert result[1] == pytest.approx(0.5)
        assert result[2] == pytest.approx(1.0)

    def test_shape_preserved(self):
        arr = np.random.rand(49)
        result = normalize(arr)
        assert result.shape == arr.shape

    def test_joker_normalize_identical(self):
        arr = np.array([1.0, 3.0, 5.0, 7.0])
        assert np.allclose(normalize(arr), jk_normalize(arr))


class TestSoftmax:
    def test_sums_to_one(self):
        arr = np.array([1.0, 2.0, 3.0])
        result = softmax(arr)
        assert result.sum() == pytest.approx(1.0)

    def test_all_positive(self):
        arr = np.array([-100.0, 0.0, 100.0])
        result = softmax(arr)
        assert (result >= 0).all()

    def test_monotonicity(self):
        arr = np.array([1.0, 2.0, 3.0])
        result = softmax(arr)
        assert result[0] < result[1] < result[2]

    def test_large_values_no_overflow(self):
        arr = np.array([1000.0, 1001.0, 1002.0])
        result = softmax(arr)
        assert not np.any(np.isnan(result))
        assert result.sum() == pytest.approx(1.0)

    def test_joker_softmax_identical(self):
        arr = np.array([2.0, 4.0, 6.0])
        assert np.allclose(softmax(arr), jk_softmax(arr))

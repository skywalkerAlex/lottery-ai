import numpy as np
import pytest

from lottery_ai.config import LotteryConfig
from lottery_ai.data.features import FeatureEngineer


@pytest.fixture
def feature_eng():
    config = LotteryConfig()
    return FeatureEngineer(config)


class TestFeatureEngineer:
    def test_compute_all_returns_expected_keys(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        expected_keys = {'gap_matrix', 'freq_matrix', 'current_gaps', 'hot_cold', 'draw_stats', 'enriched_data'}
        assert set(result.keys()) == expected_keys

    def test_gap_matrix_shape(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        assert result['gap_matrix'].shape == (50, 49)

    def test_gap_matrix_non_negative(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        assert (result['gap_matrix'] >= 0).all()

    def test_freq_matrix_shape(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        assert result['freq_matrix'].shape == (50, 49)

    def test_freq_matrix_range(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        assert result['freq_matrix'].min() >= 0.0
        assert result['freq_matrix'].max() <= 1.0

    def test_current_gaps_shape(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        assert result['current_gaps'].shape == (49,)

    def test_current_gaps_non_negative(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        assert (result['current_gaps'] >= 0).all()

    def test_hot_cold_shape(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        assert result['hot_cold'].shape == (49,)

    def test_draw_stats_shape(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        assert result['draw_stats'].shape == (50, 4)

    def test_enriched_data_shape(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        assert result['enriched_data'].shape == (50, 49 * 3)  # binary + gap_norm + freq

    def test_draw_stats_sum_column(self, feature_eng, sample_binary_data, sample_raw_data):
        result = feature_eng.compute_all(sample_binary_data, sample_raw_data)
        for i in range(len(sample_raw_data)):
            expected_sum = sum(sorted(sample_raw_data[i]))
            assert result['draw_stats'][i, 0] == expected_sum

import numpy as np
import pytest

from lottery_ai.config import LotteryConfig
from lottery_ai.engine.hybrid import HybridScorer
from lottery_ai.models.base import BaseModel


class DummyModel(BaseModel):
    def __init__(self, config, model_name, probs):
        super().__init__(config)
        self._name = model_name
        self._probs = probs

    @property
    def name(self):
        return self._name

    def compute_probabilities(self, binary_data, raw_data, meta_data, features):
        return self._probs


@pytest.fixture
def config():
    return LotteryConfig()


class TestHybridScorer:
    def test_compute_grid_returns_dataframe(self, config, sample_binary_data, sample_raw_data, sample_meta_data):
        probs = np.random.rand(49)
        models = [
            DummyModel(config, name, probs)
            for name in config.model_weights.keys()
        ]
        scorer = HybridScorer(config, models)
        features = {'enriched_data': np.random.rand(50, 147)}
        grid, model_probs = scorer.compute_grid(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        assert len(grid) == 49
        assert 'Number' in grid.columns
        assert 'Hybrid_Score' in grid.columns

    def test_grid_sorted_descending(self, config, sample_binary_data, sample_raw_data, sample_meta_data):
        rng = np.random.default_rng(42)
        models = [
            DummyModel(config, name, rng.random(49))
            for name in config.model_weights.keys()
        ]
        scorer = HybridScorer(config, models)
        features = {'enriched_data': np.random.rand(50, 147)}
        grid, _ = scorer.compute_grid(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        scores = grid['Hybrid_Score'].values
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

    def test_all_numbers_present(self, config, sample_binary_data, sample_raw_data, sample_meta_data):
        probs = np.ones(49)
        models = [
            DummyModel(config, name, probs)
            for name in config.model_weights.keys()
        ]
        scorer = HybridScorer(config, models)
        features = {'enriched_data': np.random.rand(50, 147)}
        grid, _ = scorer.compute_grid(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        assert set(grid['Number'].tolist()) == set(range(1, 50))

    def test_model_columns_present(self, config, sample_binary_data, sample_raw_data, sample_meta_data):
        probs = np.ones(49)
        models = [
            DummyModel(config, name, probs)
            for name in config.model_weights.keys()
        ]
        scorer = HybridScorer(config, models)
        features = {'enriched_data': np.random.rand(50, 147)}
        grid, _ = scorer.compute_grid(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        for name in config.model_weights.keys():
            assert name in grid.columns

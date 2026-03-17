import numpy as np
import pytest

from lottery_ai.config import LotteryConfig
from lottery_ai.data.features import FeatureEngineer
from lottery_ai.models.arima_model import ArimaModel
from lottery_ai.models.monte_carlo import MonteCarloModel
from lottery_ai.models.ensemble_model import EnsembleModel
from lottery_ai.models.financial_model import FinancialModel
from lottery_ai.utils.logger import LottoLogger


@pytest.fixture(autouse=True)
def silence_logger():
    LottoLogger.SILENT = True
    yield
    LottoLogger.SILENT = False


@pytest.fixture
def config():
    return LotteryConfig(
        history_size=10,
        monte_carlo_sims=500,
        ensemble_estimators=10,
        arima_window=10,
    )


@pytest.fixture
def features(config, sample_binary_data, sample_raw_data):
    eng = FeatureEngineer(config)
    return eng.compute_all(sample_binary_data, sample_raw_data)


class TestArimaModel:
    def test_output_shape(self, config, sample_binary_data, sample_raw_data, sample_meta_data, features):
        model = ArimaModel(config)
        probs = model.compute_probabilities(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        assert probs.shape == (49,)

    def test_output_non_negative(self, config, sample_binary_data, sample_raw_data, sample_meta_data, features):
        model = ArimaModel(config)
        probs = model.compute_probabilities(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        assert (probs >= 0).all()

    def test_output_not_all_zero(self, config, sample_binary_data, sample_raw_data, sample_meta_data, features):
        model = ArimaModel(config)
        probs = model.compute_probabilities(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        assert probs.sum() > 0

    def test_name(self, config):
        model = ArimaModel(config)
        assert model.name == "arima"


class TestMonteCarloModel:
    def test_output_shape(self, config, sample_binary_data, sample_raw_data, sample_meta_data, features):
        model = MonteCarloModel(config)
        probs = model.compute_probabilities(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        assert probs.shape == (49,)

    def test_output_non_negative(self, config, sample_binary_data, sample_raw_data, sample_meta_data, features):
        model = MonteCarloModel(config)
        probs = model.compute_probabilities(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        assert (probs >= 0).all()

    def test_name(self, config):
        model = MonteCarloModel(config)
        assert model.name == "monte_carlo"


class TestEnsembleModel:
    def test_output_shape(self, config, sample_binary_data, sample_raw_data, sample_meta_data, features):
        model = EnsembleModel(config)
        probs = model.compute_probabilities(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        assert probs.shape == (49,)

    def test_name(self, config):
        model = EnsembleModel(config)
        assert model.name == "ensemble"


class TestFinancialModel:
    def test_output_shape(self, config, sample_binary_data, sample_raw_data, sample_meta_data, features):
        model = FinancialModel(config)
        probs = model.compute_probabilities(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        assert probs.shape == (49,)

    def test_output_non_negative(self, config, sample_binary_data, sample_raw_data, sample_meta_data, features):
        model = FinancialModel(config)
        probs = model.compute_probabilities(
            sample_binary_data, sample_raw_data, sample_meta_data, features
        )
        assert (probs >= 0).all()

    def test_name(self, config):
        model = FinancialModel(config)
        assert model.name == "financial"

import numpy as np
import pytest

from joker_ai.config import JokerConfig
from joker_ai.data.features import FeatureEngineer
from joker_ai.models.arima_model import ArimaModel
from joker_ai.models.monte_carlo import MonteCarloModel
from joker_ai.models.ensemble_model import EnsembleModel
from joker_ai.models.financial_model import FinancialModel
from joker_ai.utils.logger import JokerLogger


@pytest.fixture(autouse=True)
def silence_logger():
    JokerLogger.SILENT = True
    yield
    JokerLogger.SILENT = False


@pytest.fixture
def config():
    return JokerConfig(
        history_size=10,
        monte_carlo_sims=500,
        ensemble_estimators=10,
        arima_window=10,
    )


@pytest.fixture
def main_features(config, joker_binary_data, joker_raw_data):
    eng = FeatureEngineer(config.main_max_number)
    return eng.compute_all(joker_binary_data, joker_raw_data)


@pytest.fixture
def joker_features(config, joker_binary_single, joker_raw_single):
    eng = FeatureEngineer(config.joker_max_number)
    return eng.compute_all(joker_binary_single, joker_raw_single)


class TestJokerArimaModel:
    def test_main_output_shape(self, config, joker_binary_data, joker_raw_data, sample_meta_data, main_features):
        model = ArimaModel(config, config.main_max_number, config.main_total_balls)
        probs = model.compute_probabilities(
            joker_binary_data, joker_raw_data, sample_meta_data, main_features
        )
        assert probs.shape == (45,)

    def test_joker_output_shape(self, config, joker_binary_single, joker_raw_single, sample_meta_data, joker_features):
        model = ArimaModel(config, config.joker_max_number, 1)
        probs = model.compute_probabilities(
            joker_binary_single, joker_raw_single, sample_meta_data, joker_features
        )
        assert probs.shape == (20,)

    def test_name(self, config):
        model = ArimaModel(config, 45, 5)
        assert model.name == "arima"


class TestJokerMonteCarloModel:
    def test_main_output_shape(self, config, joker_binary_data, joker_raw_data, sample_meta_data, main_features):
        model = MonteCarloModel(config, config.main_max_number, config.main_total_balls)
        probs = model.compute_probabilities(
            joker_binary_data, joker_raw_data, sample_meta_data, main_features
        )
        assert probs.shape == (45,)

    def test_name(self, config):
        model = MonteCarloModel(config, 45, 5)
        assert model.name == "monte_carlo"


class TestJokerEnsembleModel:
    def test_main_output_shape(self, config, joker_binary_data, joker_raw_data, sample_meta_data, main_features):
        model = EnsembleModel(config, config.main_max_number, config.main_total_balls)
        probs = model.compute_probabilities(
            joker_binary_data, joker_raw_data, sample_meta_data, main_features
        )
        assert probs.shape == (45,)

    def test_name(self, config):
        model = EnsembleModel(config, 45, 5)
        assert model.name == "ensemble"


class TestJokerFinancialModel:
    def test_main_output_shape(self, config, joker_binary_data, joker_raw_data, sample_meta_data, main_features):
        model = FinancialModel(config, config.main_max_number, config.main_total_balls)
        probs = model.compute_probabilities(
            joker_binary_data, joker_raw_data, sample_meta_data, main_features
        )
        assert probs.shape == (45,)

    def test_name(self, config):
        model = FinancialModel(config, 45, 5)
        assert model.name == "financial"

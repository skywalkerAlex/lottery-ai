from lottery_ai.config import LotteryConfig
from joker_ai.config import JokerConfig


class TestLotteryConfig:
    def test_defaults(self):
        cfg = LotteryConfig()
        assert cfg.total_balls == 7
        assert cfg.max_number == 49
        assert cfg.data_folder == "data/Lotto"
        assert cfg.history_size == 20

    def test_custom_values(self):
        cfg = LotteryConfig(total_balls=6, max_number=45, history_size=30)
        assert cfg.total_balls == 6
        assert cfg.max_number == 45
        assert cfg.history_size == 30

    def test_model_weights_sum(self):
        cfg = LotteryConfig()
        total = sum(cfg.model_weights.values())
        assert abs(total - 1.0) < 0.01

    def test_model_weights_keys(self):
        cfg = LotteryConfig()
        expected = {'arima', 'lstm', 'transformer', 'monte_carlo', 'ensemble', 'financial'}
        assert set(cfg.model_weights.keys()) == expected


class TestJokerConfig:
    def test_defaults(self):
        cfg = JokerConfig()
        assert cfg.main_total_balls == 5
        assert cfg.main_max_number == 45
        assert cfg.joker_max_number == 20
        assert cfg.data_folder == "data/Joker"

    def test_model_weights_sum(self):
        cfg = JokerConfig()
        total = sum(cfg.model_weights.values())
        assert abs(total - 1.0) < 0.01

    def test_model_weights_keys(self):
        cfg = JokerConfig()
        expected = {'arima', 'lstm', 'transformer', 'monte_carlo', 'ensemble', 'financial'}
        assert set(cfg.model_weights.keys()) == expected

import numpy as np

from .base import BaseModel
from ..utils.logger import LottoLogger
from ..utils.math_utils import normalize


class FinancialModel(BaseModel):
    @property
    def name(self):
        return "financial"

    def compute_probabilities(self, binary_data, raw_data, meta_data, features):
        LottoLogger.silent("info", "💹 Financial: MA Crossover + Bollinger + Volume + Momentum...")

        max_num = self.config.max_number
        n_draws = len(binary_data)
        scores = np.zeros(max_num)

        # 1. Volume-weighted exponential decay scoring
        decay = np.exp(np.linspace(-3, 0, n_draws))
        bets = meta_data[:, 0]
        winners = meta_data[:, 1]
        max_bets = np.max(bets) if np.max(bets) > 0 else 1
        norm_bets = bets / max_bets
        pressure = np.where(winners == 0, norm_bets * 1.5, norm_bets * 0.5)

        for i in range(n_draws):
            weight = decay[i] * (1 + pressure[i])
            scores += binary_data[i] * weight

        freq = features['freq_matrix']

        # 2. Moving average crossover signal (short vs long term)
        short_window = 10
        long_window = 50
        if len(freq) >= long_window:
            short_ma = freq[-short_window:].mean(axis=0)
            long_ma = freq[-long_window:].mean(axis=0)
            crossover = short_ma - long_ma
            scores += crossover * 2.0

        # 3. Bollinger Band: oversold numbers (below lower band) get a boost
        if len(freq) >= long_window:
            rolling_mean = freq[-long_window:].mean(axis=0)
            rolling_std = freq[-long_window:].std(axis=0) + 1e-9
            z_score = (freq[-1] - rolling_mean) / rolling_std
            oversold_boost = np.clip(-z_score, 0, 2) * 0.3
            scores += oversold_boost

        # 4. Momentum: rate of change in frequency
        if len(freq) >= 20:
            momentum = freq[-1] - freq[-20]
            scores += momentum * 1.5

        return normalize(scores)

import numpy as np

from .base import BaseModel
from ..utils.logger import JokerLogger


class MonteCarloModel(BaseModel):
    @property
    def name(self):
        return "monte_carlo"

    def compute_probabilities(self, binary_data, raw_data, meta_data, features):
        JokerLogger.silent(
            "info",
            f"🎲 Monte Carlo: {self.config.monte_carlo_sims} sims with recency + gap adjustment..."
        )

        n_draws = len(raw_data)
        decay = np.exp(np.linspace(-2, 0, n_draws))

        weighted_counts = np.zeros(self.max_number)
        for i, draw in enumerate(raw_data):
            for ball in draw:
                if 1 <= ball <= self.max_number:
                    weighted_counts[ball - 1] += decay[i]

        current_gaps = features['current_gaps']
        gap_boost = 1.0 + np.clip(current_gaps / 50.0, 0, 0.5)

        weights = weighted_counts * gap_boost
        weights = weights ** 1.3
        probs_dist = weights / weights.sum()

        draw_counts = np.zeros(self.max_number)
        for _ in range(self.config.monte_carlo_sims):
            draw = np.random.choice(self.max_number, self.total_balls, replace=False, p=probs_dist)
            draw_counts[draw] += 1

        return draw_counts / self.config.monte_carlo_sims

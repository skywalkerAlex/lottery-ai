import pandas as pd

from ..utils.math_utils import normalize


class HybridScorer:
    def __init__(self, config, models):
        self.config = config
        self.models = models

    def compute_grid(self, binary_data, raw_data, meta_data, features, max_number):
        model_probs = {}
        for model in self.models:
            probs = model.compute_probabilities(
                binary_data, raw_data, meta_data, features)
            model_probs[model.name] = normalize(probs)

        results = pd.DataFrame(
            {'Number': range(1, max_number + 1)})
        for name, probs in model_probs.items():
            results[name] = probs

        weights = self.config.model_weights
        results['Hybrid_Score'] = sum(
            results[name] * weights.get(name, 0) for name in model_probs
        )

        results = results.sort_values(
            'Hybrid_Score', ascending=False).reset_index(drop=True)
        return results, model_probs

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from .base import BaseModel
from ..utils.logger import LottoLogger
from ..utils.math_utils import normalize


class ArimaModel(BaseModel):
    @property
    def name(self):
        return "arima"

    def compute_probabilities(self, binary_data, raw_data, meta_data, features):
        LottoLogger.silent("info", "📉 ARIMA: Forecasting number trends with gap adjustment...")
        probs = np.zeros(self.config.max_number)
        window = self.config.arima_window
        current_gaps = features['current_gaps']

        for num_idx in range(self.config.max_number):
            col_data = binary_data[:, num_idx]
            series = pd.Series(col_data).rolling(window=window).sum().dropna().values

            if len(series) < 20:
                probs[num_idx] = np.mean(col_data)
                continue

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ARIMA(series, order=(2, 1, 0)).fit()
                    forecast = model.forecast(steps=1)[0]
                    base_prob = max(0, forecast / window)
                    gap_factor = 1.0 + min(current_gaps[num_idx] / 100.0, 0.3)
                    probs[num_idx] = base_prob * gap_factor
            except Exception:
                probs[num_idx] = (series[-1] / window) if len(series) > 0 else np.mean(col_data)

        return normalize(probs)

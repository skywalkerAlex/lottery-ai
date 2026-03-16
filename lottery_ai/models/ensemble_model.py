import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
import xgboost as xgb

from .base import BaseModel
from ..utils.logger import LottoLogger


class EnsembleModel(BaseModel):
    @property
    def name(self):
        return "ensemble"

    def compute_probabilities(self, binary_data, raw_data, meta_data, features):
        LottoLogger.silent("info", "🌲 ML Ensemble: RF + XGBoost + ExtraTrees on enriched features...")

        enriched = features['enriched_data']
        hs = self.config.history_size
        n_est = self.config.ensemble_estimators

        X, y = [], []
        for i in range(hs, len(enriched)):
            X.append(enriched[i - hs:i].flatten())
            y.append(binary_data[i])

        X, y = np.array(X), np.array(y)
        curr = enriched[-hs:].flatten().reshape(1, -1)

        rf = RandomForestRegressor(n_estimators=n_est, n_jobs=-1, random_state=42)
        rf.fit(X, y)
        rf_pred = rf.predict(curr)[0]

        xg = MultiOutputRegressor(
            xgb.XGBRegressor(n_estimators=n_est, n_jobs=-1, verbosity=0, random_state=42)
        )
        xg.fit(X, y)
        xg_pred = xg.predict(curr)[0]

        et = ExtraTreesRegressor(n_estimators=n_est, n_jobs=-1, random_state=42)
        et.fit(X, y)
        et_pred = et.predict(curr)[0]

        return (rf_pred + xg_pred + et_pred) / 3.0

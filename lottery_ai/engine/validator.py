import random
import numpy as np

from ..utils.logger import LottoLogger
from ..data.features import FeatureEngineer


class Validator:
    def __init__(self, config, hybrid_scorer, data_loader):
        self.config = config
        self.scorer = hybrid_scorer
        self.loader = data_loader
        self.feature_eng = FeatureEngineer(config)

    def walk_forward(self, test_draws=None):
        test_draws = test_draws or self.config.validation_draws

        full_binary = self.loader.binary_data.copy()
        full_raw = self.loader.raw_data.copy()
        full_meta = self.loader.meta_data.copy()
        full_dates = self.loader.df['Date'].dt.strftime('%Y-%m-%d').values

        LottoLogger.section(
            f"🔍 VALIDATION: LAST {test_draws} DRAWS (Walk-Forward)")
        LottoLogger.table(
            f"{'Epoch':<5} | {'Date':<12} | {'Actual Numbers':<40} "
            f"| {'Hits (Top 15)':<15} | {'Hits (Ticket)'}"
        )
        LottoLogger.separator("-", 110)

        metrics_top15 = []
        metrics_ticket = []

        was_silent = LottoLogger.SILENT
        LottoLogger.SILENT = True

        try:
            for i in range(test_draws):
                predict_idx = len(full_binary) - test_draws + i

                binary_slice = full_binary[:predict_idx]
                raw_slice = full_raw[:predict_idx]
                meta_slice = full_meta[:predict_idx]

                features = self.feature_eng.compute_all(
                    binary_slice, raw_slice)

                actual_list = sorted(list(set(int(x)
                                     for x in full_raw[predict_idx])))
                actual_set = set(actual_list)
                date = full_dates[predict_idx]

                grid, _ = self.scorer.compute_grid(
                    binary_slice, raw_slice, meta_slice, features
                )

                top_15 = set(grid.head(15)['Number'].tolist())
                hits_15 = len(actual_set & top_15)
                metrics_top15.append(hits_15)

                top_10 = grid.head(10)['Number'].tolist()
                wild = grid.iloc[10:20]['Number'].tolist()
                random.seed(42 + i)
                ticket = set(
                    random.sample(top_10, min(5, len(top_10)))
                    + random.sample(wild, min(2, len(wild)))
                )
                hits_ticket = len(actual_set & ticket)
                metrics_ticket.append(hits_ticket)

                hit_emoji = "🔥" if hits_15 >= 4 else "✨" if hits_15 >= 3 else "  "
                ticket_hit_emoji = "🔥" if hits_ticket >= 4 else "✨" if hits_ticket >= 3 else "  "
                LottoLogger.table(
                    f"{i + 1:<5} | {date:<12} | {str(actual_list):<40} "
                    f"| {hits_15}/7 {hit_emoji} | {hits_ticket}/7 {ticket_hit_emoji}"
                )

        finally:
            LottoLogger.SILENT = was_silent

        LottoLogger.separator("-", 110)
        avg_15 = np.mean(metrics_top15)
        avg_ticket = np.mean(metrics_ticket)
        LottoLogger.info(f"📊 AVG ACCURACY (Top 15 Scope): {avg_15:.2f} / 7")
        LottoLogger.info(
            f"🎫 AVG ACCURACY (Final Ticket): {avg_ticket:.2f} / 7")
        LottoLogger.separator("=", 110)

        return avg_15, avg_ticket

import random
import numpy as np

from ..utils.logger import JokerLogger
from ..data.features import FeatureEngineer


class Validator:
    def __init__(self, config, main_scorer, joker_scorer, data_loader):
        self.config = config
        self.main_scorer = main_scorer
        self.joker_scorer = joker_scorer
        self.loader = data_loader
        self.main_feat_eng = FeatureEngineer(config.main_max_number)
        self.joker_feat_eng = FeatureEngineer(config.joker_max_number)

    def walk_forward(self, test_draws=None):
        test_draws = test_draws or self.config.validation_draws

        full_main_binary = self.loader.main_binary.copy()
        full_main_raw = self.loader.main_raw.copy()
        full_joker_binary = self.loader.joker_binary.copy()
        full_joker_raw = self.loader.joker_raw.copy()
        full_meta = self.loader.meta_data.copy()
        full_dates = self.loader.df['Date'].dt.strftime('%Y-%m-%d').values

        JokerLogger.section(
            f"🔍 VALIDATION: LAST {test_draws} DRAWS (Walk-Forward)")
        JokerLogger.table(
            f"{'Epoch':<5} | {'Date':<12} | {'Actual (5+Joker)':<35} "
            f"| {'Main Hits (Top 12)':<20} | {'Main Hits (Ticket)':<20} | {'Joker Hit'}"
        )
        JokerLogger.separator("-", 120)

        metrics_top = []
        metrics_ticket = []
        metrics_joker = []

        was_silent = JokerLogger.SILENT
        JokerLogger.SILENT = True

        try:
            for i in range(test_draws):
                predict_idx = len(full_main_binary) - test_draws + i

                main_bin_slice = full_main_binary[:predict_idx]
                main_raw_slice = full_main_raw[:predict_idx]
                joker_bin_slice = full_joker_binary[:predict_idx]
                joker_raw_slice = full_joker_raw[:predict_idx]
                meta_slice = full_meta[:predict_idx]

                main_features = self.main_feat_eng.compute_all(
                    main_bin_slice, main_raw_slice)
                joker_features = self.joker_feat_eng.compute_all(
                    joker_bin_slice, joker_raw_slice)

                actual_main = sorted(list(set(int(x) for x in full_main_raw[predict_idx])))
                actual_main_set = set(actual_main)
                actual_joker = int(full_joker_raw[predict_idx][0])
                date = full_dates[predict_idx]

                main_grid, _ = self.main_scorer.compute_grid(
                    main_bin_slice, main_raw_slice, meta_slice, main_features,
                    self.config.main_max_number
                )

                joker_grid, _ = self.joker_scorer.compute_grid(
                    joker_bin_slice, joker_raw_slice, meta_slice, joker_features,
                    self.config.joker_max_number
                )

                top_12 = set(main_grid.head(12)['Number'].tolist())
                hits_top = len(actual_main_set & top_12)
                metrics_top.append(hits_top)

                top_8 = main_grid.head(8)['Number'].tolist()
                wild = main_grid.iloc[8:18]['Number'].tolist()
                random.seed(42 + i)
                ticket = set(
                    random.sample(top_8, min(4, len(top_8)))
                    + random.sample(wild, min(1, len(wild)))
                )
                hits_ticket = len(actual_main_set & ticket)
                metrics_ticket.append(hits_ticket)

                predicted_joker = int(joker_grid.iloc[0]['Number'])
                joker_hit = 1 if predicted_joker == actual_joker else 0
                top_3_joker = set(joker_grid.head(3)['Number'].tolist())
                joker_in_top3 = actual_joker in top_3_joker
                metrics_joker.append(joker_hit)

                hit_emoji = "🔥" if hits_top >= 3 else "✨" if hits_top >= 2 else "  "
                joker_emoji = "🃏" if joker_hit else ("🎯" if joker_in_top3 else "  ")

                actual_str = f"{actual_main} + [{actual_joker}]"
                JokerLogger.table(
                    f"{i + 1:<5} | {date:<12} | {actual_str:<35} "
                    f"| {hits_top}/5 {hit_emoji:<3}            | {hits_ticket}/5               | {joker_hit}/1 {joker_emoji}"
                )

        finally:
            JokerLogger.SILENT = was_silent

        JokerLogger.separator("-", 120)
        avg_top = np.mean(metrics_top)
        avg_ticket = np.mean(metrics_ticket)
        avg_joker = np.mean(metrics_joker)
        JokerLogger.info(f"📊 AVG ACCURACY Main (Top 12 Scope): {avg_top:.2f} / 5")
        JokerLogger.info(f"🎫 AVG ACCURACY Main (Final Ticket): {avg_ticket:.2f} / 5")
        JokerLogger.info(f"🃏 AVG ACCURACY Joker: {avg_joker:.2f} / 1")
        JokerLogger.separator("=", 120)

        return avg_top, avg_ticket, avg_joker

import os
import random
from datetime import datetime

from ..config import JokerConfig
from ..data.loader import DataLoader
from ..data.features import FeatureEngineer
from ..models.arima_model import ArimaModel
from ..models.lstm_model import LstmModel
from ..models.transformer_model import TransformerModel
from ..models.monte_carlo import MonteCarloModel
from ..models.ensemble_model import EnsembleModel
from ..models.financial_model import FinancialModel
from .hybrid import HybridScorer
from .validator import Validator
from ..utils.logger import JokerLogger


class Predictor:
    def __init__(self, config=None):
        self.config = config or JokerConfig()
        self.loader = DataLoader(self.config)
        self.main_feat_eng = FeatureEngineer(self.config.main_max_number)
        self.joker_feat_eng = FeatureEngineer(self.config.joker_max_number)

        self.main_models = [
            ArimaModel(self.config, self.config.main_max_number, self.config.main_total_balls),
            LstmModel(self.config, self.config.main_max_number, self.config.main_total_balls),
            TransformerModel(self.config, self.config.main_max_number, self.config.main_total_balls),
            MonteCarloModel(self.config, self.config.main_max_number, self.config.main_total_balls),
            EnsembleModel(self.config, self.config.main_max_number, self.config.main_total_balls),
            FinancialModel(self.config, self.config.main_max_number, self.config.main_total_balls),
        ]

        self.joker_models = [
            ArimaModel(self.config, self.config.joker_max_number, 1),
            LstmModel(self.config, self.config.joker_max_number, 1),
            TransformerModel(self.config, self.config.joker_max_number, 1),
            MonteCarloModel(self.config, self.config.joker_max_number, 1),
            EnsembleModel(self.config, self.config.joker_max_number, 1),
            FinancialModel(self.config, self.config.joker_max_number, 1),
        ]

        self.main_scorer = HybridScorer(self.config, self.main_models)
        self.joker_scorer = HybridScorer(self.config, self.joker_models)
        self.validator = Validator(
            self.config, self.main_scorer, self.joker_scorer, self.loader)

    def validate(self, test_draws=None):
        if not self.loader.load():
            return
        self.validator.walk_forward(test_draws)

    def predict(self):
        if not self.loader.load():
            return

        main_binary, main_raw, meta = self.loader.get_main_data()
        joker_binary, joker_raw, _ = self.loader.get_joker_data()

        main_features = self.main_feat_eng.compute_all(main_binary, main_raw)
        joker_features = self.joker_feat_eng.compute_all(joker_binary, joker_raw)

        JokerLogger.section("🧠 COMPUTING MAIN NUMBER PROBABILITIES (6 Models)")
        main_grid, _ = self.main_scorer.compute_grid(
            main_binary, main_raw, meta, main_features, self.config.main_max_number)

        JokerLogger.section("🃏 COMPUTING JOKER PROBABILITIES (6 Models)")
        joker_grid, _ = self.joker_scorer.compute_grid(
            joker_binary, joker_raw, meta, joker_features, self.config.joker_max_number)

        model_names = [m.name for m in self.main_models]

        JokerLogger.section(
            f"📈 TOP {self.config.top_n_display} MAIN NUMBER PROBABILITIES (5 from 1-{self.config.main_max_number})")

        header = f"{'Num':<5} | {'Hybrid':<8}"
        for mn in model_names:
            header += f" | {mn:<12}"
        JokerLogger.table(header)
        JokerLogger.separator("-", len(header) + 10)

        for i in range(self.config.top_n_display):
            row = main_grid.iloc[i]
            n = int(row['Number'])
            trend = "🔥" if row.get('arima', 0) > 0.6 else "❄️" if row.get(
                'arima', 0) < 0.2 else "  "
            line = f"{n:<5} | {row['Hybrid_Score']:.4f}  "
            for mn in model_names:
                if mn in main_grid.columns:
                    line += f" | {row[mn]:.4f}      "
            line += f" {trend}"
            JokerLogger.table(line)

        JokerLogger.section(f"🃏 TOP JOKER PROBABILITIES (1 from 1-{self.config.joker_max_number})")

        header_j = f"{'Num':<5} | {'Hybrid':<8}"
        for mn in model_names:
            header_j += f" | {mn:<12}"
        JokerLogger.table(header_j)
        JokerLogger.separator("-", len(header_j) + 10)

        for i in range(min(10, len(joker_grid))):
            row = joker_grid.iloc[i]
            n = int(row['Number'])
            line = f"{n:<5} | {row['Hybrid_Score']:.4f}  "
            for mn in model_names:
                if mn in joker_grid.columns:
                    line += f" | {row[mn]:.4f}      "
            JokerLogger.table(line)

        top_pool = main_grid.head(self.config.ticket_core_pool)['Number'].tolist()
        wild_pool = main_grid.iloc[
            self.config.ticket_wild_pool_start:self.config.ticket_wild_pool_end
        ]['Number'].tolist()

        random.seed()
        core = random.sample(top_pool, self.config.ticket_core_picks)
        wild = random.sample(wild_pool, self.config.ticket_wild_picks)
        main_ticket = sorted(core + wild)
        joker_number = int(joker_grid.iloc[0]['Number'])

        JokerLogger.separator("=", 60)
        JokerLogger.result(f"🃏 OPTIMAL TICKET  =>  {main_ticket}  +  Joker: [{joker_number}]")
        JokerLogger.separator("=", 60)

        self._write_results_file(main_grid, joker_grid, main_ticket, joker_number, model_names)

        return main_ticket, joker_number

    def _write_results_file(self, main_grid, joker_grid, main_ticket, joker_number, model_names):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        result_path = os.path.join(
            "result", f"Joker_Numbers_{now.replace(':', '_').replace(' ', '_').replace('-', '_')}.txt")
        os.makedirs("result", exist_ok=True)

        total_draws = len(self.loader.main_raw)
        date_range_start = self.loader.df['Date'].min().strftime('%Y-%m-%d')
        date_range_end = self.loader.df['Date'].max().strftime('%Y-%m-%d')

        lines = []
        lines.append("=" * 60)
        lines.append("🃏🃏🃏  JOKER AI PREDICTION ENGINE  🃏🃏🃏")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"📅 Generated: {now}")
        lines.append(
            f"📊 Dataset: {total_draws} draws ({date_range_start} to {date_range_end})")
        lines.append(
            f"🤖 Models: {len(self.main_models)} (ARIMA, LSTM+Attention, Transformer, Monte Carlo, Ensemble, Financial)")
        lines.append("")
        lines.append("-" * 60)
        lines.append("🏆  PREDICTED TICKET FOR NEXT DRAW")
        lines.append("-" * 60)
        lines.append("")

        ball_strs = [f"  [ {n:>2} ]" for n in main_ticket]
        lines.append("   Main: " + "  ".join(ball_strs))
        lines.append(f"   Joker: [ {joker_number:>2} ]")
        lines.append("")
        lines.append(f"   🎯 Main Numbers: {main_ticket}")
        lines.append(f"   🃏 Joker Number: {joker_number}")
        lines.append("")
        lines.append("-" * 60)
        lines.append(
            f"📈  TOP {self.config.top_n_display} MAIN NUMBERS BY HYBRID SCORE")
        lines.append("-" * 60)
        lines.append("")

        header = f"  {'Rank':<6} {'Num':<5} {'Hybrid':<9}"
        for mn in model_names:
            header += f" {mn:<10}"
        header += " Trend"
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))

        for i in range(self.config.top_n_display):
            row = main_grid.iloc[i]
            n = int(row['Number'])
            trend = "🔥 Hot" if row.get('arima', 0) > 0.6 else "❄️ Cold" if row.get(
                'arima', 0) < 0.2 else "➡️ Neutral"
            line = f"  {i+1:<6} {n:<5} {row['Hybrid_Score']:.4f}  "
            for mn in model_names:
                if mn in main_grid.columns:
                    line += f" {row[mn]:.4f}    "
            line += f" {trend}"
            lines.append(line)

        lines.append("")
        lines.append("-" * 60)
        lines.append("🃏  TOP JOKER NUMBERS BY HYBRID SCORE")
        lines.append("-" * 60)
        lines.append("")

        for i in range(min(10, len(joker_grid))):
            row = joker_grid.iloc[i]
            n = int(row['Number'])
            marker = " ⭐" if i == 0 else ""
            line = f"  {i+1:<6} {n:<5} {row['Hybrid_Score']:.4f}{marker}"
            lines.append(line)

        lines.append("")
        lines.append("-" * 60)
        lines.append("📋  MODEL WEIGHTS")
        lines.append("-" * 60)
        lines.append("")
        for name, weight in self.config.model_weights.items():
            bar = "█" * int(weight * 40) + "░" * (40 - int(weight * 40))
            lines.append(f"  {name:<14} {bar} {weight:.0%}")

        lines.append("")
        lines.append("=" * 60)
        lines.append("⚠️  DISCLAIMER: Lottery draws are random events.")
        lines.append("   This prediction is for entertainment purposes only.")
        lines.append("=" * 60)

        with open(result_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")

        JokerLogger.success(f"📄 Results saved to: {result_path}")

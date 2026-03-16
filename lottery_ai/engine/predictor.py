import os
import random
from datetime import datetime

from ..config import LotteryConfig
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
from ..utils.logger import LottoLogger


class Predictor:
    def __init__(self, config=None):
        self.config = config or LotteryConfig()
        self.loader = DataLoader(self.config)
        self.feature_eng = FeatureEngineer(self.config)

        self.models = [
            ArimaModel(self.config),
            LstmModel(self.config),
            TransformerModel(self.config),
            MonteCarloModel(self.config),
            EnsembleModel(self.config),
            FinancialModel(self.config),
        ]
        self.scorer = HybridScorer(self.config, self.models)
        self.validator = Validator(self.config, self.scorer, self.loader)

    def validate(self, test_draws=None):
        if not self.loader.load():
            return
        self.validator.walk_forward(test_draws)

    def predict(self):
        if not self.loader.load():
            return

        binary, raw, meta = self.loader.get_data()
        features = self.feature_eng.compute_all(binary, raw)

        LottoLogger.section("🧠 COMPUTING PROBABILITIES (6 Models)")
        grid, _ = self.scorer.compute_grid(binary, raw, meta, features)

        LottoLogger.section(
            f"📈 TOP {self.config.top_n_display} NUMBER PROBABILITIES"
        )

        model_names = [m.name for m in self.models]
        header = f"{'Num':<5} | {'Hybrid':<8}"
        for mn in model_names:
            header += f" | {mn:<12}"
        LottoLogger.table(header)
        LottoLogger.separator("-", len(header) + 10)

        for i in range(self.config.top_n_display):
            row = grid.iloc[i]
            n = int(row['Number'])
            trend = "🔥" if row.get('arima', 0) > 0.6 else "❄️" if row.get(
                'arima', 0) < 0.2 else "  "
            line = f"{n:<5} | {row['Hybrid_Score']:.4f}  "
            for mn in model_names:
                if mn in grid.columns:
                    line += f" | {row[mn]:.4f}      "
            line += f" {trend}"
            LottoLogger.table(line)

        top_pool = grid.head(self.config.ticket_core_pool)['Number'].tolist()
        wild_pool = grid.iloc[
            self.config.ticket_wild_pool_start:self.config.ticket_wild_pool_end
        ]['Number'].tolist()

        random.seed()
        core = random.sample(top_pool, self.config.ticket_core_picks)
        wild = random.sample(wild_pool, self.config.ticket_wild_picks)
        ticket = sorted(core + wild)

        LottoLogger.separator("=", 55)
        LottoLogger.result(f"🎰 OPTIMAL TICKET  =>  {ticket}")
        LottoLogger.separator("=", 55)

        self._write_results_file(grid, ticket, model_names)

        return ticket

    def _write_results_file(self, grid, ticket, model_names):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        result_path = os.path.join(
            "result", f"Lotto_Numbers_{now.replace(':', '_').replace(' ', '_').replace('-', '_')}.txt")
        os.makedirs("result", exist_ok=True)

        total_draws = len(self.loader.raw_data)
        date_range_start = self.loader.df['Date'].min().strftime('%Y-%m-%d')
        date_range_end = self.loader.df['Date'].max().strftime('%Y-%m-%d')

        lines = []
        lines.append("=" * 60)
        lines.append("🎰🎰🎰  LOTTERY AI PREDICTION ENGINE  🎰🎰🎰")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"📅 Generated: {now}")
        lines.append(
            f"📊 Dataset: {total_draws} draws ({date_range_start} to {date_range_end})")
        lines.append(
            f"🤖 Models: {len(self.models)} (ARIMA, LSTM+Attention, Transformer, Monte Carlo, Ensemble, Financial)")
        lines.append("")
        lines.append("-" * 60)
        lines.append("🏆  PREDICTED TICKET FOR NEXT DRAW")
        lines.append("-" * 60)
        lines.append("")

        ball_strs = [f"  [ {n:>2} ]" for n in ticket]
        lines.append("   " + "  ".join(ball_strs))
        lines.append("")
        lines.append(f"   🎯 Numbers: {ticket}")
        lines.append("")
        lines.append("-" * 60)
        lines.append(
            f"📈  TOP {self.config.top_n_display} NUMBERS BY HYBRID SCORE")
        lines.append("-" * 60)
        lines.append("")

        header = f"  {'Rank':<6} {'Num':<5} {'Hybrid':<9}"
        for mn in model_names:
            header += f" {mn:<10}"
        header += " Trend"
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))

        for i in range(self.config.top_n_display):
            row = grid.iloc[i]
            n = int(row['Number'])
            trend = "🔥 Hot" if row.get('arima', 0) > 0.6 else "❄️ Cold" if row.get(
                'arima', 0) < 0.2 else "➡️ Neutral"
            line = f"  {i+1:<6} {n:<5} {row['Hybrid_Score']:.4f}  "
            for mn in model_names:
                if mn in grid.columns:
                    line += f" {row[mn]:.4f}    "
            line += f" {trend}"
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

        LottoLogger.success(f"📄 Results saved to: {result_path}")

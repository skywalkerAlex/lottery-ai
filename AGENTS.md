# AGENTS.md - AI Agent Instructions

## Project Overview

Greek Lottery (OPAP) prediction engine using an ensemble of 6 AI/ML models.
Predicts 7 numbers from 1-49 for the Greek Lotto game.

## Architecture

```
lottery_ai/                      # Main Python package
    config.py                    # All hyperparameters (LotteryConfig dataclass)
    data/
        loader.py                # Excel data loading, 6/7-ball handling, binary encoding
        features.py              # Feature engineering: gaps, frequency, hot/cold, draw stats
    models/
        base.py                  # Abstract BaseModel interface
        arima_model.py           # ARIMA time-series forecasting with gap adjustment
        lstm_model.py            # Bidirectional LSTM with attention on enriched features
        transformer_model.py     # Self-attention transformer on draw sequences
        monte_carlo.py           # Recency-weighted + gap-adjusted Monte Carlo simulation
        ensemble_model.py        # Random Forest + XGBoost + ExtraTrees stacking
        financial_model.py       # MA crossover, Bollinger bands, volume, momentum
    engine/
        hybrid.py                # HybridScorer: weighted combination of all model outputs
        validator.py             # Walk-forward validation on historical draws
        predictor.py             # Main pipeline: load -> features -> models -> score -> ticket
    utils/
        logger.py                # Colored console logger with SILENT mode
        math_utils.py            # normalize(), softmax() helpers
```

## Entry Point

`lottery_ai_engine.py` - Runs validation (last 10 draws) then prediction for next draw.

## Key Patterns

- All models implement `BaseModel.compute_probabilities()` returning shape `(49,)` probability arrays
- `FeatureEngineer` provides enriched features (binary + gap + frequency = 147 dims per draw)
- `HybridScorer` combines 6 model outputs with configurable weights from `LotteryConfig`
- Walk-forward validation: trains on data before each test draw, never peeks ahead
- Data is cached in RAM after first load (DataLoader._loaded flag)

## Data Format

- `Lotto/*.xlsx` - Excel files with draws from 1990-2026
- Each file: skip 4 header rows, columns: ID, Date, B1-B6 (or B1-B7), Bets, Winners
- Pre-2009 files have only 6 balls; 7th ball is imputed

## Configuration

Edit `LotteryConfig` in `lottery_ai/config.py` to tune:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `history_size` | 20 | Sequence length for LSTM/Transformer/Ensemble |
| `model_weights` | dict | Per-model weight in hybrid scoring |
| `monte_carlo_sims` | 30000 | Number of MC simulations |
| `lstm_epochs` | 30 | Max LSTM training epochs |
| `transformer_epochs` | 30 | Max Transformer training epochs |
| `ensemble_estimators` | 100 | Trees per ensemble model |
| `arima_window` | 40 | Rolling window for ARIMA smoothing |

## Dependencies

numpy, pandas, openpyxl, statsmodels, scikit-learn, xgboost, tensorflow

## Running

```bash
uv run python lottery_ai_engine.py
```

## Adding a New Model

1. Create `lottery_ai/models/my_model.py`
2. Implement `BaseModel` with `name` property and `compute_probabilities()` method
3. Add to `Predictor.models` list in `lottery_ai/engine/predictor.py`
4. Add weight entry in `LotteryConfig.model_weights`

## Testing Changes

```python
from lottery_ai.engine.predictor import Predictor
p = Predictor()
p.validate(test_draws=20)  # Compare accuracy before/after changes
```

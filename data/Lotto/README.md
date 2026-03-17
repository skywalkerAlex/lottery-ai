# Lotto AI Prediction Engine

Prediction engine for the **OPAP Lotto** game (Greek 7/49 lottery) using an ensemble of 6 AI/ML models with feature engineering and hybrid scoring.

## Game Rules

- Pick **7 numbers** from **1 to 49**
- Historical data available from **1990 to 2026**

## Architecture

```
lottery_ai/
    config.py                    # LotteryConfig dataclass (all hyperparameters)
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

## Models

| Model | Technique | What It Captures |
|-------|-----------|-----------------|
| ARIMA | Time-series forecasting | Trend in each number's appearance frequency |
| LSTM + Attention | Bidirectional LSTM with attention mechanism | Sequential patterns in enriched feature space (147 dims) |
| Transformer | Multi-head self-attention on draw sequences | Long-range dependencies between draws |
| Monte Carlo | Gap-adjusted weighted simulation (30k sims) | Probability distribution with recency and overdue signals |
| ML Ensemble | Random Forest + XGBoost + ExtraTrees | Non-linear patterns in historical feature vectors |
| Financial | MA crossover, Bollinger bands, momentum | Market-inspired technical indicators on number frequencies |

## Configuration

Edit `LotteryConfig` in `lottery_ai/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `history_size` | 20 | Sequence length for LSTM/Transformer/Ensemble |
| `total_balls` | 7 | Numbers per draw |
| `max_number` | 49 | Maximum ball number |
| `monte_carlo_sims` | 30000 | Number of MC simulations |
| `lstm_epochs` | 30 | Max LSTM training epochs |
| `transformer_epochs` | 30 | Max Transformer training epochs |
| `ensemble_estimators` | 100 | Trees per ensemble model |
| `arima_window` | 40 | Rolling window for ARIMA smoothing |

## Data

The `Lotto/` folder contains Excel files (`lotto_YYYY.xlsx`) with draw history from 1990 to 2026. Each file has columns: ID, Date, B1-B6 (or B1-B7), Bets, Winners. Pre-2009 files have 6 balls; the 7th ball is imputed.

## Usage

```bash
uv run python lottery_ai_engine.py
```

## Validation

Walk-forward validation trains on data before each test draw and never peeks ahead:

```
Epoch | Date       | Actual Numbers                          | Hits (Top 15)  | Hits (Ticket)
1     | 2025-12-20 | [3, 11, 17, 28, 33, 41, 46]           | 4/7            | 2/7
...
AVG ACCURACY (Top 15 Scope): X.XX / 7
AVG ACCURACY (Final Ticket): X.XX / 7
```

# Joker AI Prediction Engine

Prediction engine for the **OPAP Joker** game (Greek 5/45 + 1/20 lottery) using an ensemble of 6 AI/ML models with feature engineering and hybrid scoring.

## Game Rules

- Pick **5 main numbers** from **1 to 45**
- Pick **1 Joker number** from **1 to 20**
- Historical data available from **1997 to 2025**

## Architecture

```
joker_ai/
    config.py                    # JokerConfig dataclass (all hyperparameters)
    data/
        loader.py                # Excel data loading, binary encoding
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
| LSTM + Attention | Bidirectional LSTM with attention mechanism | Sequential patterns in enriched feature space |
| Transformer | Multi-head self-attention on draw sequences | Long-range dependencies between draws |
| Monte Carlo | Gap-adjusted weighted simulation (30k sims) | Probability distribution with recency and overdue signals |
| ML Ensemble | Random Forest + XGBoost + ExtraTrees | Non-linear patterns in historical feature vectors |
| Financial | MA crossover, Bollinger bands, momentum | Market-inspired technical indicators on number frequencies |

## Configuration

Edit `JokerConfig` in `joker_ai/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `history_size` | 20 | Sequence length for LSTM/Transformer/Ensemble |
| `main_total_balls` | 5 | Main numbers per draw |
| `main_max_number` | 45 | Maximum main ball number |
| `joker_max_number` | 20 | Maximum Joker ball number |
| `monte_carlo_sims` | 30000 | Number of MC simulations |
| `lstm_epochs` | 30 | Max LSTM training epochs |
| `transformer_epochs` | 30 | Max Transformer training epochs |
| `ensemble_estimators` | 100 | Trees per ensemble model |
| `arima_window` | 40 | Rolling window for ARIMA smoothing |

## Data

The `Joker/` folder contains Excel files (`Joker_YYYY.xlsx`) with draw history from 1997 to 2025. Each file includes main numbers (5 balls from 1-45) and the Joker number (1-20).

## Usage

```bash
uv run python joker_ai_engine.py
```

## Validation

Walk-forward validation trains on data before each test draw and never peeks ahead. The engine validates predictions for both main numbers and the Joker number separately.

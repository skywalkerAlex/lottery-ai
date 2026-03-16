# Lottery AI Prediction Engine

An advanced lottery number prediction system for OPAP Lotto (Greek 7/49 lottery) using an ensemble of 6 AI/ML models with feature engineering and hybrid scoring.

## How It Works

The engine combines multiple prediction strategies:

| Model | Technique | What It Captures |
|-------|-----------|-----------------|
| ARIMA | Time-series forecasting | Trend in each number's appearance frequency |
| LSTM + Attention | Bidirectional LSTM with attention mechanism | Sequential patterns in enriched feature space (147 dims) |
| Transformer | Multi-head self-attention on draw sequences | Long-range dependencies between draws |
| Monte Carlo | Gap-adjusted weighted simulation (30k sims) | Probability distribution with recency and overdue signals |
| ML Ensemble | Random Forest + XGBoost + ExtraTrees | Non-linear patterns in historical feature vectors |
| Financial | MA crossover, Bollinger bands, momentum | Market-inspired technical indicators on number frequencies |

A **Hybrid Scorer** combines all 6 model outputs with configurable weights to produce a final probability ranking for all 49 numbers.

## Feature Engineering

The system extracts rich features beyond raw numbers:

- **Gap analysis** - Draws since each number last appeared (overdue detection)
- **Rolling frequency** - Appearance rate over sliding 50-draw windows
- **Hot/cold scores** - Recent vs. historical frequency differential
- **Draw statistics** - Sum, range, odd/even ratio, consecutive count
- **Enriched tensor** - 147-dimensional feature vector per draw (binary + gap + frequency)

## Project Structure

```
Opap/
    lottery_ai/                  # Main package
        config.py                # Configuration & hyperparameters
        data/
            loader.py            # Excel data loading & parsing
            features.py          # Feature engineering pipeline
        models/
            base.py              # Abstract base model interface
            arima_model.py       # ARIMA with gap adjustment
            lstm_model.py        # Bidirectional LSTM + Attention
            transformer_model.py # Multi-head self-attention Transformer
            monte_carlo.py       # Recency-weighted Monte Carlo
            ensemble_model.py    # RF + XGBoost + ExtraTrees
            financial_model.py   # Financial technical indicators
        engine/
            hybrid.py            # Hybrid probability scorer
            validator.py         # Walk-forward validation
            predictor.py         # Main prediction pipeline
        utils/
            logger.py            # Colored console logger
            math_utils.py        # Normalization helpers
    Lotto/                       # Historical draw data (1990-2026)
    Joker/                       # Joker game data (1997-2025)
    lottery_ai_engine.py         # Entry point
    pyproject.toml               # Project configuration
    AGENTS.md                    # Instructions for AI agents
    README.md                    # This file
```

## Requirements

- Python >= 3.11, < 3.13
- Dependencies: numpy, pandas, openpyxl, statsmodels, scikit-learn, xgboost, tensorflow

## Installation

```bash
uv sync
```

## Usage

```bash
uv run python lottery_ai_engine.py
```

This will:

1. **Load Data** - Parse all historical xlsx files from the Lotto folder
2. **Validate** - Run walk-forward validation on the last 10 draws (trains on past data, never peeks ahead)
3. **Predict** - Generate probability rankings and an optimal 7-number ticket for the next draw

## Configuration

All hyperparameters are centralized in `lottery_ai/config.py`:

```python
LotteryConfig(
    history_size=20,           # Sequence length for temporal models
    total_balls=7,             # Numbers per draw
    max_number=49,             # Maximum ball number
    monte_carlo_sims=30000,    # MC simulation count
    lstm_epochs=30,            # LSTM training epochs
    transformer_epochs=30,     # Transformer training epochs
    ensemble_estimators=100,   # Trees per ensemble model
    model_weights={            # Hybrid scoring weights
        'arima': 0.10,
        'lstm': 0.25,
        'transformer': 0.20,
        'monte_carlo': 0.10,
        'ensemble': 0.20,
        'financial': 0.15,
    },
)
```

## Validation Output

The walk-forward validation shows hit rates for each historical draw:

```
Epoch | Date       | Actual Numbers                          | Hits (Top 15)  | Hits (Ticket)
1     | 2025-12-20 | [3, 11, 17, 28, 33, 41, 46]           | 4/7            | 2/7
...
AVG ACCURACY (Top 15 Scope): X.XX / 7
AVG ACCURACY (Final Ticket): X.XX / 7
```

## Improvements Over Original

| Area | Before | After |
|------|--------|-------|
| Architecture | Single monolithic file | Modular package with 15+ files |
| Features | Raw binary vectors (49 dims) | Enriched features (147 dims: binary + gap + frequency) |
| LSTM | Basic 3-layer LSTM | Bidirectional LSTM with attention mechanism |
| Transformer | N/A | New: Multi-head self-attention model |
| Monte Carlo | Simple frequency weighting | Recency-weighted + gap-adjusted probabilities |
| Ensemble | RF + XGBoost average | RF + XGBoost + ExtraTrees triple ensemble |
| Financial | Basic decay scoring | MA crossover + Bollinger bands + momentum |
| History window | 12 draws | 20 draws (better temporal context) |
| Validation | Basic backtesting | Proper walk-forward (no data leakage) |

## Disclaimer

Lottery draws are random events. This engine uses statistical and machine learning techniques to identify patterns in historical data, but **cannot guarantee** any predictions. Use responsibly and for entertainment purposes only.

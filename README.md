# OPAP Lottery AI Prediction Engine

Advanced lottery number prediction system for Greek OPAP games using an ensemble of 6 AI/ML models (ARIMA, LSTM with Attention, Transformer, Monte Carlo, ML Ensemble, Financial Indicators) with feature engineering and hybrid scoring.

## Supported Games

| Game | Numbers | Data Range | Details |
|------|---------|------------|---------|
| **Lotto** | 7 from 1-49 | 1990 - 2026 | [Lotto README](Lotto/README.md) |
| **Joker** | 5 from 1-45 + 1 from 1-20 | 1997 - 2025 | [Joker README](Joker/README.md) |

## Project Structure

```
Opap/
    lottery_ai/              # Lotto prediction package (7/49)
    joker_ai/                # Joker prediction package (5/45 + 1/20)
    Lotto/                   # Lotto historical draw data (xlsx)
    Joker/                   # Joker historical draw data (xlsx)
    lottery_ai_engine.py     # Lotto entry point
    joker_ai_engine.py       # Joker entry point
    pyproject.toml           # Project configuration & dependencies
```

## Models

Both engines share the same 6-model architecture:

- **ARIMA** - Time-series forecasting with gap adjustment
- **LSTM + Attention** - Bidirectional LSTM with attention on enriched features
- **Transformer** - Multi-head self-attention on draw sequences
- **Monte Carlo** - Recency-weighted + gap-adjusted simulation (30k runs)
- **ML Ensemble** - Random Forest + XGBoost + ExtraTrees stacking
- **Financial** - MA crossover, Bollinger bands, momentum indicators

A **Hybrid Scorer** combines all 6 model outputs with configurable weights.

## Quick Start

```bash
# Install dependencies
uv sync

# Run Lotto predictions
uv run python lottery_ai_engine.py

# Run Joker predictions
uv run python joker_ai_engine.py
```

## Requirements

- Python >= 3.11, < 3.13
- Dependencies: numpy, pandas, openpyxl, statsmodels, scikit-learn, xgboost, tensorflow

## Documentation

- [Lotto README](Lotto/README.md) - Lotto game details, architecture, and configuration
- [Joker README](Joker/README.md) - Joker game details, architecture, and configuration
- [AGENTS.md](AGENTS.md) - AI agent instructions, coding guidelines, and contribution patterns
- [Note.md](Note.md) - Instructions to clone the repo and run locally

## Disclaimer

Lottery draws are random events. This engine uses statistical and machine learning techniques to identify patterns in historical data, but **cannot guarantee** any predictions. Use responsibly and for entertainment purposes only.

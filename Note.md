# Setup Notes

## Prerequisites

- **Python** >= 3.11, < 3.13
- **uv** - Python package manager ([install guide](https://docs.astral.sh/uv/getting-started/installation/))
- **Git**

## Clone the Repository

```bash
git clone https://github.com/skywalkerAlex/lottery-ai.git
cd lottery-ai
```

## Install Dependencies

```bash
uv sync
```

This will create a virtual environment and install all required packages: numpy, pandas, openpyxl, statsmodels, scikit-learn, xgboost, tensorflow.

## Running Locally

### Lotto (7/49)

```bash
uv run python lottery_ai_engine.py
```

### Joker (5/45 + 1/20)

```bash
uv run python joker_ai_engine.py
```

Each engine will:

1. Load historical draw data from Excel files
2. Run walk-forward validation on the last 10 draws
3. Generate probability rankings and an optimal ticket for the next draw

## Troubleshooting

- If `uv` is not installed, you can install it with:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- On Windows, use:
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- If TensorFlow fails to install, ensure you have Python 3.11 or 3.12 (TensorFlow does not yet support 3.13+).

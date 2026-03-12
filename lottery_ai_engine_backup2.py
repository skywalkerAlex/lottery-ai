import numpy as np
import pandas as pd
import warnings
import os
import glob
from collections import Counter
import random

# AI/ML Libraries
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# Setup Logging & Environment
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class LottoLogger:
    @staticmethod
    def info(msg): print(f"[\033[94mINFO\033[0m] {msg}")
    @staticmethod
    def success(msg): print(f"[\033[92mSUCCESS\033[0m] {msg}")
    @staticmethod
    def warn(msg): print(f"[\033[93mWARN\033[0m] {msg}")
    @staticmethod
    def error(msg): print(f"[\033[91mERROR\033[0m] {msg}")

    @staticmethod
    def section(title):
        print(f"\n\033[1m{'='*15} {title} {'='*15}\033[0m")


class LotteryAnalyzer:
    def __init__(self, history_size=12, total_balls=7, max_number=49):
        """
        :param total_balls: Number of balls to predict (Set to 7 per requirements)
        """
        self.history_size = history_size
        self.total_balls = total_balls
        self.max_number = max_number
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.data = None
        self.df = None

    def load_data(self, folder="Lotto"):
        LottoLogger.section("DATA INGESTION")
        files = glob.glob(os.path.join(folder, "*.xlsx"))
        if not files:
            LottoLogger.error(f"No .xlsx files found in folder: {folder}")
            return False

        all_draws = []

        for file in sorted(files):
            try:
                # We read from index 4 (5th row) and tell pandas there is NO header row
                # This ensures we don't lose the first data row as a column name
                df_raw = pd.read_excel(file, skiprows=4, header=None)
                if df_raw.empty:
                    continue

                # Clean strings that might have thousand separators (dots)
                # This fixes issues where '4.034.799' prevents numeric conversion
                df_raw = df_raw.astype(str).replace(r'[\.,]', '', regex=True)

                # Identify the Date column (usually index 1)
                # We'll try to parse index 1 as a date
                dates = pd.to_datetime(
                    df_raw.iloc[:, 1], dayfirst=True, errors='coerce')

                # Handling Missing Dates: If a date is NaT, take previous + 7 days
                if dates.isna().any():
                    dates = dates.tolist()
                    for i in range(len(dates)):
                        if pd.isna(dates[i]):
                            # If first date is missing, we use a placeholder or find first valid
                            if i > 0:
                                dates[i] = dates[i-1] + pd.Timedelta(days=7)
                            else:
                                # Look ahead for first valid date then subtract
                                first_valid = next(
                                    (d for d in dates if pd.notna(d)), pd.Timestamp.now())
                                dates[i] = first_valid
                    dates = pd.Series(dates)

                # Identify which columns contain valid lottery numbers (1-49)
                # We look at the first few rows to decide
                valid_ball_indices = []
                for col_idx in range(2, len(df_raw.columns)):
                    col_data = pd.to_numeric(
                        df_raw.iloc[:, col_idx], errors='coerce')
                    # A column is a "Ball Column" if its mean value is within a reasonable range
                    # and most values are between 1 and max_number
                    if col_data.dropna().between(1, self.max_number).sum() > (len(col_data) * 0.5):
                        valid_ball_indices.append(col_idx)
                        if len(valid_ball_indices) == self.total_balls:
                            break

                # Slicing the dataframe
                subset = pd.DataFrame({'Date': dates})
                for i, col_idx in enumerate(valid_ball_indices):
                    subset[f'B{i+1}'] = pd.to_numeric(
                        df_raw.iloc[:, col_idx], errors='coerce')

                # Drop rows where Date or basic balls are missing
                # clean_df = subset.dropna(
                #     subset=['Date'] + [f'B{i+1}' for i in range(len(valid_ball_indices[:6]))]).copy()
                clean_df = subset.dropna(
                    subset=[f'B{i+1}' for i in range(min(6, len(valid_ball_indices)))]).copy()

                # If we found fewer than total_balls, fill with the row median (common for 6-ball years)
                current_found = len(valid_ball_indices)
                if current_found < self.total_balls and not clean_df.empty:
                    for i in range(current_found + 1, self.total_balls + 1):
                        ball_cols = [f'B{j}' for j in range(
                            1, current_found + 1)]
                        clean_df[f'B{i}'] = clean_df[ball_cols].median(
                            axis=1).astype(int)

                if not clean_df.empty:
                    all_draws.append(clean_df)
                    LottoLogger.success(
                        f"Parsed {os.path.basename(file)}: {len(clean_df)} draws found.")
                    # LottoLogger.info(f"df_raw\n {df_raw}")
                    # LottoLogger.info(f"dates\n {dates}")
                    # if "lotto_199" in os.path.basename(file):
                    #     LottoLogger.info(
                    #         f"valid_ball_indices\t {valid_ball_indices}")
                    #     LottoLogger.info(f"subset\n {subset}")
                    #     LottoLogger.info(f"clean_df\n {clean_df}")
                else:
                    LottoLogger.warn(
                        f"No valid data rows found in {os.path.basename(file)}")

            except Exception as e:
                LottoLogger.error(
                    f"Error processing {os.path.basename(file)}: {str(e)}")

        if not all_draws:
            LottoLogger.error("No data could be loaded from any files.")
            return False

        # Merge all years to Build final dataset
        self.df = pd.concat(all_draws, ignore_index=True).sort_values('Date')
        self.data = self.df[[f'B{i}' for i in range(
            1, self.total_balls + 1)]].values

        LottoLogger.success(f"Dataset compiled: {len(self.data)} draws found.")
        LottoLogger.info(
            f"Date range: {self.df['Date'].min().date()} to {self.df['Date'].max().date()}")
        return True

    def predict_arima(self):
        LottoLogger.section(
            f"ARIMA: Modeling {self.total_balls} individual time-series...")
        preds = []
        for i in range(self.total_balls):
            try:
                # Using 5,1,0 order for standard trend detection
                model = ARIMA(self.data[:, i], order=(5, 1, 0)).fit()
                # Add a tiny bit of random noise to avoid fixed mean points
                val = float(model.forecast(steps=1)[
                            0]) + np.random.uniform(-1.5, 1.5)
                preds.append(val)
            except:
                preds.append(float(np.median(self.data[:, i])))

        processed_preds = self._finalize(preds)
        LottoLogger.info(f"Arima predictions: {processed_preds}")
        return processed_preds

    def predict_lstm(self):
        LottoLogger.section(
            "LSTM: Training Deep Learning model on sequence dependencies - Training for 100 epochs (with EarlyStopping)...")
        scaled = self.scaler.fit_transform(self.data)
        X, y = [], []
        for i in range(self.history_size, len(scaled)):
            X.append(scaled[i-self.history_size:i])
            y.append(scaled[i])

        X, y = np.array(X), np.array(y)
        model = Sequential([
            LSTM(128, input_shape=(X.shape[1],
                 X.shape[2]), return_sequences=True),
            Dropout(0.3),
            LSTM(64),
            Dense(32, activation='relu'),
            Dense(self.total_balls)
        ])
        model.compile(optimizer='adam', loss='mse')
        # Early stopping stops training if loss doesn't improve for 5 epochs
        monitor = EarlyStopping(
            monitor='loss', patience=5, restore_best_weights=True)

        model.fit(X, y, epochs=100, verbose=0,
                  batch_size=32, callbacks=[monitor])

        last_seq = scaled[-self.history_size:].reshape(
            1, self.history_size, self.total_balls)
        raw_pred = model.predict(last_seq, verbose=0)
        # De-normalize and add volatility
        preds = self.scaler.inverse_transform(raw_pred)[0]
        processed_preds = self._finalize(preds)
        LottoLogger.info(f"LSTM predictions: {processed_preds}")
        return processed_preds

    def predict_monte_carlo(self):
        LottoLogger.section(
            "Monte Carlo: Simulating 20,000 draws from weighted distribution...")
        flat = self.data.flatten()
        counts = Counter(flat)

        # Weighting: favor both hot and cold numbers slightly to increase variance
        weights = [counts.get(
            i, 1) ** 1.2 for i in range(1, self.max_number + 1)]
        probs = np.array(weights) / sum(weights)

        sims = [np.random.choice(range(
            1, self.max_number+1), self.total_balls, replace=False, p=probs) for _ in range(20000)]
        most_common = Counter(np.concatenate(
            sims)).most_common(self.total_balls + 5)
        # Ensure conversion to standard Python integers for clean logging
        # Randomly select 7 from top 12 to avoid repeat results
        selection = random.sample(
            [n for n, c in most_common], self.total_balls)
        results = sorted(selection)
        LottoLogger.info(f"Monte Carlo predictions: {results}")
        return results

    def predict_ml_ensemble(self):
        LottoLogger.section(
            "ML Ensemble: Evaluating Random Forest and XGBoost regressors in parallel training...")
        X, y = [], []
        for i in range(self.history_size, len(self.data)):
            X.append(self.data[i-self.history_size:i].flatten())
            y.append(self.data[i])

        X_np, y_np = np.array(X), np.array(y)
        rf = RandomForestRegressor(n_estimators=100).fit(X_np, y_np)
        xgr = xgb.XGBRegressor(n_estimators=100).fit(X_np, y_np)

        current_features = [self.data[-self.history_size:].flatten()]
        pred = (rf.predict(current_features) +
                xgr.predict(current_features)) / 2

        processed_preds = self._finalize(pred[0])
        LottoLogger.info(f"RF & XGBoost predictions: {processed_preds}")
        return processed_preds

    def predict_financial(self):
        LottoLogger.section(
            "Financial: Pivot Range (CPR) and Volume Weighting (VWAP)...")
        # 1. Exponential VWAP - Custom VWAP: Weights more recent draws heavier
        weights = np.linspace(0.8, 1.2, len(self.data))
        vwap = np.average(self.data, axis=0, weights=weights)
        # center = int(np.mean(vwap))
        LottoLogger.info(f"Current Market Gravity (VWAP): {vwap}")

        # # 2. Pivot Range Sum Analysis
        # draw_sums = np.sum(self.data, axis=1)
        # # Central Pivot Range based on recent draw sums
        # pivot = (max(draw_sums[-5:]) + min(draw_sums[-5:]) + draw_sums[-1]) / 3
        # LottoLogger.info(
        #     f"Gravity Center: {center} | Pivot Target Sum: {int(pivot)}")

        # # Return a spread of 7 numbers around the gravity center
        # # 3. Create a spread around the Gravity Center
        # # We use the pivot to slightly shift the spread up or down
        # shift = 1 if pivot > np.mean(draw_sums) else -1
        # spread = [center + i + shift for i in range(-3, 4)]

        # # Use the per-column VWAP as the baseline for prediction
        # processed_preds = self._finalize(spread)
        # LottoLogger.info(f"Market Center (VWAP): {np.mean(spread):.2f}")
        # LottoLogger.info(f"Financial predictions: {processed_preds}")
        # return processed_preds
        # Instead of a tight spread, use VWAP as anchors with high variance
        spread = []
        for val in vwap:
            jitter = np.random.randint(-10, 11)
            spread.append(int(val) + jitter)

        processed = self._finalize(spread)
        LottoLogger.info(f"Financials predictions: {processed}")
        return processed

    def _finalize(self, pred):
        """Clean prediction: 1-49 range, unique values, exactly total_balls long."""
        # 1. Clip and convert to int
        # Convert to standard Python floats/ints and clip to 1-49
        # clean_vals = np.clip(pred, 1, self.max_number)
        clean_vals = [int(round(x)) for x in np.clip(pred, 1, self.max_number)]

        # 2. Force uniqueness
        unique_res = []
        # Add predicted values first
        for n in clean_vals:
            val = int(round(n))
            if val not in unique_res:
                unique_res.append(val)

        # 3. Fill missing slots if duplicates were removed
        while len(unique_res) < self.total_balls:
            n = np.random.randint(1, self.max_number + 1)
            if n not in unique_res:
                unique_res.append(n)

        return sorted(unique_res[:self.total_balls])

    def run(self):
        if not self.load_data():
            LottoLogger.error("Process aborted: No data available.")
            return

        # LottoLogger.section("RETURN")
        # return
        LottoLogger.section("COMPUTING PREDICTIONS")
        results = {
            "ARIMA Model": self.predict_arima(),
            "LSTM Neural": self.predict_lstm(),
            "Monte Carlo": self.predict_monte_carlo(),
            "ML Ensemble": self.predict_ml_ensemble(),
            "Financials ": self.predict_financial()
        }

        LottoLogger.section("RESULTS FOR NEXT DRAW")
        for method, ticket in results.items():
            print(f"{method:15} ⮕  \033[92m{ticket}\033[0m")

        # Calculate Hybrid Consensus
        all_nums = [n for sub in results.values() for n in sub]
        # consensus = [int(n) for n, c in Counter(
        #     all_nums).most_common(self.total_balls)]
        top_candidates = [n for n, c in Counter(all_nums).most_common(12)]
        # Seed with current time for true variance per run
        random.seed()
        consensus = sorted(random.sample(top_candidates, self.total_balls))

        print("\n" + "-"*55)
        print(
            f"ULTIMATE HYBRID TICKET ({self.total_balls} balls) ⮕  \033[1;93m{sorted(consensus)}\033[0m")
        print("-" * 55 + "\n")


if __name__ == "__main__":
    # Initialize with 7 balls
    LottoLogger.section("Initialize with 7 balls")
    analyzer = LotteryAnalyzer(total_balls=7)
    analyzer.run()
    LottoLogger.section("Completed")

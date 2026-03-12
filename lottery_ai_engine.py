import numpy as np
import pandas as pd
import warnings
import os
import glob
import logging
from collections import Counter
import random
from Logger import LottoLogger

# 1. Suppress TensorFlow/CUDA Logs (Must be before importing TF)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" # Force CPU to avoid CUDA errors

# AI/ML Libraries
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

# 2. Further suppress TF logging
tf.get_logger().setLevel(logging.ERROR)
# Setup Logging & Environment
warnings.filterwarnings("ignore")

class LotteryAnalyzer:
    def __init__(self, history_size=12, total_balls=7, max_number=49):
        self.history_size = history_size
        self.total_balls = total_balls
        self.max_number = max_number
        self.df = None
        self.raw_data = None  # Original numbers
        self.binary_data = None # Multi-hot encoded (Rows x 49)
        self.meta_data = None # Bets and Winners

    def load_data(self, folder="Lotto"):
        # 1. RAM Caching: If data exists, skip loading
        if self.df is not None:
            return True
        
        LottoLogger.silent("section", "DATA INGESTION & TRANSFORMATION")
        files = glob.glob(os.path.join(folder, "*.xlsx"))
        if not files: 
            LottoLogger.error(f"No .xlsx files found in folder: {folder}")
            return False

        all_draws = []
        for file in sorted(files):
            try:
                LottoLogger.silent("info", f"Inspecting file: {os.path.basename(file)}")
                
                df_raw = pd.read_excel(file, skiprows=4, header=None)
                if df_raw.empty: 
                    LottoLogger.silent("warn", f"   -> File {os.path.basename(file)} is empty. Skipping.")
                    continue
                    
                # Clean dots/commas for entire DF to handle currency/bets
                df_raw = df_raw.astype(str).replace(r'[\.,]', '', regex=True)
                
                # Date Fixing Logic (Column 1)
                dates = pd.to_datetime(df_raw.iloc[:, 1], dayfirst=True, errors='coerce')
                if dates.isna().any():
                    dates_list = dates.tolist()
                    for i in range(len(dates_list)):
                        if pd.isna(dates_list[i]):
                            if i > 0: dates_list[i] = dates_list[i-1] + pd.Timedelta(days=7)
                            else: dates_list[i] = pd.Timestamp.now()
                    dates = pd.Series(dates_list)

                # --- STRICT COLUMN MAPPING LOGIC ---
                # Fixed: Cols 2-7 are always Balls 1-6
                ball_cols = [2, 3, 4, 5, 6, 7]
                
                # Dynamic: Check Col 8 (Index 8) to see if it's the 7th Ball
                has_7th_ball = False
                if df_raw.shape[1] > 8:
                    col8_vals = pd.to_numeric(df_raw.iloc[:, 8], errors='coerce')
                    valid_ratio = col8_vals.dropna().between(1, self.max_number).mean()
                    if valid_ratio > 0.5:
                        has_7th_ball = True
                        ball_cols.append(8)
                        LottoLogger.silent("info", f"   -> Detected 7th ball column at index 8")
                    else:
                        LottoLogger.silent("warn", f"   -> Column 8 identified as Bets/Other (Not a ball)")

                # Define Meta Data Indices based on structure
                if has_7th_ball:
                    bets_idx = 9
                    winners_idx = 10
                else:
                    bets_idx = 8
                    winners_idx = 9

                # Construct Subset
                subset = pd.DataFrame({'Date': dates})
                
                # 1. Map Balls 1-6 (Indices 2-7)
                for i in range(6):
                    subset[f'B{i+1}'] = pd.to_numeric(df_raw.iloc[:, ball_cols[i]], errors='coerce')
                
                # 2. Map or Generate Ball 7
                if has_7th_ball:
                    subset['B7'] = pd.to_numeric(df_raw.iloc[:, 8], errors='coerce')
                else:
                    LottoLogger.silent("warn", "   -> Only 6 balls detected. Initializing random 7th ball column.")
                    # We fill with randoms immediately so the B7 column exists for the dropna check
                    subset['B7'] = np.random.randint(1, self.max_number + 1, size=len(subset))
                
                # 3. Meta Data (Bets/Winners)
                try:
                    if df_raw.shape[1] > bets_idx:
                        subset['Bets'] = pd.to_numeric(df_raw.iloc[:, bets_idx], errors='coerce').fillna(0)
                    else:
                        subset['Bets'] = 0
                    if df_raw.shape[1] > winners_idx:
                        subset['Winners'] = pd.to_numeric(df_raw.iloc[:, winners_idx], errors='coerce').fillna(0)
                    else:
                        subset['Winners'] = 0
                except:
                    subset['Bets'] = 0
                    subset['Winners'] = 0

                # 4. Clean & Finalize
                # Drop rows where any of the 7 balls are NaN
                clean_df = subset.dropna(subset=[f'B{i}' for i in range(1, 8)]).copy()
                
                if not clean_df.empty:
                    all_draws.append(clean_df)
                    LottoLogger.silent("success", f"   -> Processed {len(clean_df)} draws.")
                else:
                    LottoLogger.silent("warn", f"   -> File {os.path.basename(file)} resulted in empty data after cleaning.")
                    
            except Exception as e:
                LottoLogger.error(f"Error processing {os.path.basename(file)}: {e}")

        if not all_draws: 
            LottoLogger.error("No data could be loaded from any files.")
            return False
        
        self.df = pd.concat(all_draws, ignore_index=True).sort_values('Date')
        self.raw_data = self.df[[f'B{i}' for i in range(1, self.total_balls + 1)]].values.astype(int)
        self.meta_data = self.df[['Bets', 'Winners']].values
        
        self.binary_data = np.zeros((len(self.raw_data), self.max_number))
        for i, draw in enumerate(self.raw_data):
            for ball in draw:
                if 1 <= ball <= self.max_number:
                    self.binary_data[i, ball-1] = 1.0
        
        LottoLogger.silent("success", f"Matrix Built: {self.binary_data.shape} (Draws x Numbers)")
        return True

    def calculate_arima_probs(self):
        LottoLogger.silent("info", "ARIMA: Forecasting individual number trends...")
        probs = np.zeros(self.max_number)
        window = 30
        
        for num_idx in range(self.max_number):
            col_data = self.binary_data[:, num_idx]
            series = pd.Series(col_data).rolling(window=window).sum().dropna().values
            if len(series) < 20: 
                probs[num_idx] = np.mean(col_data)
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ARIMA(series, order=(2,1,0)).fit()
                    forecast = model.forecast(steps=1)[0]
                    probs[num_idx] = max(0, forecast / window) 
            except:
                probs[num_idx] = series[-1] / window

        return self._normalize(probs)

    def calculate_lstm_probs(self):
        LottoLogger.silent("info", "LSTM: Calculating probabilities via Deep Learning...")
        X, y = [], []
        for i in range(self.history_size, len(self.binary_data)):
            X.append(self.binary_data[i-self.history_size:i])
            y.append(self.binary_data[i])
        
        X, y = np.array(X), np.array(y)
        
        model = Sequential([
            LSTM(128, input_shape=(X.shape[1], X.shape[2]), return_sequences=True),
            Dropout(0.2),
            LSTM(128, input_shape=(X.shape[1], X.shape[2]), return_sequences=True),
            Dropout(0.2),
            LSTM(128, input_shape=(X.shape[1], X.shape[2]), return_sequences=False),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dense(self.max_number, activation='sigmoid') 
        ])
        
        model.compile(optimizer='adam', loss='binary_crossentropy')
        early_stop = EarlyStopping(monitor='loss', patience=3)
        model.fit(X, y, epochs=20, batch_size=32, verbose=0, callbacks=[early_stop])
        
        last_seq = self.binary_data[-self.history_size:].reshape(1, self.history_size, self.max_number)
        probs = model.predict(last_seq, verbose=0)[0]
        return probs

    def calculate_monte_carlo_probs(self):
        LottoLogger.silent("info", "Monte Carlo: Probability distribution from simulations...")
        flat = self.raw_data.flatten()
        counts = Counter(flat)
        weights = np.array([counts.get(i, 0) ** 1.5 for i in range(1, self.max_number + 1)])
        probs_dist = weights / weights.sum()
        
        sims = 20000
        draw_counts = np.zeros(self.max_number)
        for _ in range(sims):
            draw = np.random.choice(range(self.max_number), self.total_balls, replace=False, p=probs_dist)
            draw_counts[draw] += 1
            
        return draw_counts / sims

    def calculate_ensemble_probs(self):
        LottoLogger.silent("info", "ML Ensemble: Multi-Output Regression (RF + XGB)...")
        X, y = [], []
        for i in range(self.history_size, len(self.binary_data)):
            seq = self.binary_data[i-self.history_size:i].flatten()
            X.append(seq)
            y.append(self.binary_data[i])
        
        X, y = np.array(X), np.array(y)
        curr_feat = self.binary_data[-self.history_size:].flatten().reshape(1, -1)

        # Random Forest
        rf = RandomForestRegressor(n_estimators=50, n_jobs=-1)
        rf.fit(X, y)
        rf_probs = rf.predict(curr_feat)[0]
        
        # XGBoost
        xg = MultiOutputRegressor(xgb.XGBRegressor(n_estimators=50, n_jobs=-1))
        xg.fit(X, y)
        xg_probs = xg.predict(curr_feat)[0]
        
        return (rf_probs + xg_probs) / 2

    def calculate_financial_probs(self):
        LottoLogger.silent("info", "Financial: Volume & Winner Adjusted Analysis...")
        scores = np.zeros(self.max_number)
        total_draws = len(self.binary_data)
        decay_weights = np.exp(np.linspace(-3, 0, total_draws))
        
        bets = self.meta_data[:, 0]
        winners = self.meta_data[:, 1]
        max_bets = np.max(bets) if np.max(bets) > 0 else 1
        normalized_bets = bets / max_bets
        
        pressure = []
        for i in range(total_draws):
            if winners[i] == 0:
                p = normalized_bets[i] * 1.5
            else:
                p = normalized_bets[i] * 0.5
            pressure.append(p)
        
        pressure = np.array(pressure)
        for i in range(total_draws):
            draw = self.binary_data[i]
            weight = decay_weights[i] * (1 + pressure[i])
            scores += draw * weight
            
        return self._normalize(scores)

    def _normalize(self, arr):
        return (arr - np.min(arr)) / (np.max(arr) - np.min(arr) + 1e-9)

    def _compute_hybrid_grid(self):
        p_arima = self.calculate_arima_probs()
        p_lstm  = self.calculate_lstm_probs()
        p_mc    = self.calculate_monte_carlo_probs()
        p_ens   = self.calculate_ensemble_probs()
        p_fin   = self.calculate_financial_probs()

        # results = pd.DataFrame({
        #     'Number': range(1, self.max_number + 1),
        #     'ARIMA': p_arima,
        #     'LSTM': p_lstm,
        #     'MonteCarlo': p_mc,
        #     'Ensemble': p_ens,
        #     'Financial': p_fin
        # })

        # results['Hybrid_Score'] = (
        #     results['ARIMA'] * 0.15 + 
        #     results['LSTM'] * 0.30 +
        #     results['MonteCarlo'] * 0.15 + 
        #     results['Ensemble'] * 0.25 + 
        #     results['Financial'] * 0.15
        # )
        results = pd.DataFrame({
            'Number': range(1, self.max_number + 1),
            'ARIMA': p_arima, 'LSTM': p_lstm, 'MonteCarlo': p_mc,
            'Ensemble': p_ens, 'Financial': p_fin
        })

        results['Hybrid_Score'] = (
            results['ARIMA'] * 0.15 + results['LSTM'] * 0.30 +
            results['MonteCarlo'] * 0.15 + results['Ensemble'] * 0.25 + 
            results['Financial'] * 0.15
        )
        return results.sort_values(by='Hybrid_Score', ascending=False).reset_index(drop=True)

    def validate_accuracy(self, test_draws=10):
        LottoLogger.SILENT = True # Suppress training logs
        if not self.load_data(): return
        
        # Backup Full Data
        full_binary = self.binary_data.copy()
        full_raw = self.raw_data.copy()
        full_meta = self.meta_data.copy()
        full_dates = self.df['Date'].dt.strftime('%Y-%m-%d').values
        
        LottoLogger.section(f"VALIDATION REPORT: LAST {test_draws} DRAWS")
        print(f"{'Epoch':<5} | {'Date':<12} | {'Actual Winning Numbers':<40} | {'Hits (Top 15)':<15} | {'Hits (Ticket)'}")
        print("-" * 110)
        
        metrics_top15 = []
        metrics_ticket = []

        try:
            for i in range(test_draws):
                # Target Index (moving backwards from end)
                # Example: If 10 draws, i=0 means predict draw at index (Len-10)
                predict_idx = len(full_binary) - test_draws + i
                
                # Slice Data: Train on everything BEFORE predict_idx
                self.binary_data = full_binary[:predict_idx]
                self.raw_data = full_raw[:predict_idx]
                self.meta_data = full_meta[:predict_idx]
                
                # The Truth
                actual_list = sorted([int(x) for x in full_raw[predict_idx]])
                actual_set = set(actual_list)
                date = full_dates[predict_idx]
                
                # Run AI
                grid = self._compute_hybrid_grid()
                
                # Metric 1: Is the winner in our Top 15?
                top_15_nums = set(grid.head(15)['Number'].tolist())
                hits_15 = len(actual_set.intersection(top_15_nums))
                metrics_top15.append(hits_15)
                
                # Metric 2: Generated Ticket Hits
                top_10 = grid.head(10)['Number'].tolist()
                wild = grid.iloc[10:20]['Number'].tolist()
                random.seed(42 + i) # Fixed seed for reproducible validation
                ticket = set(random.sample(top_10, 5) + random.sample(wild, 2))
                hits_ticket = len(actual_set.intersection(ticket))
                metrics_ticket.append(hits_ticket)
                
                print(f"{i+1:<5} | {date:<12} | {str(sorted(list(actual_list))):<40} | {hits_15}/7 found      | {hits_ticket}/7")
        
        finally:
            LottoLogger.SILENT = False # Restore logging

        print("-" * 110)
        print(f"AVG ACCURACY (Top 15 Scope): {np.mean(metrics_top15):.2f} / 7 correct numbers identified.")
        print(f"AVG ACCURACY (Final Ticket): {np.mean(metrics_ticket):.2f} / 7 correct numbers picked.")
        print("=" * 110 + "\n")
        
        # Restore Data
        self.binary_data = full_binary
        self.raw_data = full_raw
        self.meta_data = full_meta


    def run_prediction(self):
        # RAM Cache ensures this is instant if validation ran first
        if not self.load_data(): return

        LottoLogger.section("CALCULATING PROBABILITIES")
        results = self._compute_hybrid_grid()

        LottoLogger.section("TOP 15 NUMBER PROBABILITIES")
        print(f"{'Num':<5} | {'Hybrid':<8} | {'LSTM':<8} | {'Fin(Vol)':<8} | {'Trend'}")
        print("-" * 55)
        
        for i in range(15):
            row = results.iloc[i]
            n = int(row['Number'])
            trend = "🔥" if row['ARIMA'] > 0.6 else "❄️"
            print(f"{n:<5} | {row['Hybrid_Score']:.4f}   | {row['LSTM']:.4f}   | {row['Financial']:.4f}     | {trend}")

        top_candidates = results.head(10)['Number'].tolist()
        wildcards = results.iloc[10:20]['Number'].tolist()
        
        random.seed()
        ticket_core = random.sample(top_candidates, 5)
        ticket_wild = random.sample(wildcards, 2)
        final_ticket = sorted(ticket_core + ticket_wild)

        print("\n" + "="*55)
        print(f"OPTIMAL PROBABILITY TICKET ⮕  \033[1;93m{final_ticket}\033[0m")
        print("="*55 + "\n")

if __name__ == "__main__":
    analyzer = LotteryAnalyzer(total_balls=7)
    
    # Run Validation First
    analyzer.validate_accuracy(test_draws=10)
    
    # Then Run Prediction for Next Draw
    analyzer.run_prediction()


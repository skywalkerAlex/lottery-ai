import os
import glob
import numpy as np
import pandas as pd

from ..utils.logger import LottoLogger


class DataLoader:
    def __init__(self, config):
        self.config = config
        self.df = None
        self.raw_data = None
        self.binary_data = None
        self.meta_data = None
        self._loaded = False

    def _generate_unique_7th_ball(self, row_balls, max_number):
        """Generate a random 7th ball that doesn't duplicate any existing ball in the row."""
        existing = set(int(b) for b in row_balls if not pd.isna(b) and 1 <= int(b) <= max_number)
        available = [n for n in range(1, max_number + 1) if n not in existing]
        return np.random.choice(available) if available else np.random.randint(1, max_number + 1)

    def load(self):
        if self._loaded:
            return True

        LottoLogger.silent("section", "DATA INGESTION & TRANSFORMATION")
        folder = self.config.data_folder
        files = glob.glob(os.path.join(folder, "*.xlsx"))
        if not files:
            LottoLogger.error(f"No .xlsx files found in folder: {folder}")
            return False

        all_draws = []
        for file in sorted(files):
            try:
                LottoLogger.silent("info", f"📂 Inspecting: {os.path.basename(file)}")
                df_raw = pd.read_excel(file, skiprows=4, header=None)
                if df_raw.empty:
                    continue

                df_raw = df_raw.astype(str).replace(r'[\.,]', '', regex=True)

                dates = pd.to_datetime(df_raw.iloc[:, 1], dayfirst=True, errors='coerce')
                if dates.isna().any():
                    dates_list = dates.tolist()
                    for i in range(len(dates_list)):
                        if pd.isna(dates_list[i]):
                            if i > 0:
                                dates_list[i] = dates_list[i - 1] + pd.Timedelta(days=7)
                            else:
                                dates_list[i] = pd.Timestamp.now()
                    dates = pd.Series(dates_list)

                ball_cols = [2, 3, 4, 5, 6, 7]
                has_7th_ball = False

                if df_raw.shape[1] > 8:
                    col8_vals = pd.to_numeric(df_raw.iloc[:, 8], errors='coerce')
                    valid_ratio = col8_vals.dropna().between(1, self.config.max_number).mean()
                    if valid_ratio > 0.5:
                        has_7th_ball = True
                        ball_cols.append(8)
                        LottoLogger.silent("info", "   🎱 Detected 7th ball at column 8")

                bets_idx = 9 if has_7th_ball else 8
                winners_idx = 10 if has_7th_ball else 9

                subset = pd.DataFrame({'Date': dates})
                for i in range(6):
                    subset[f'B{i + 1}'] = pd.to_numeric(df_raw.iloc[:, ball_cols[i]], errors='coerce')

                if has_7th_ball:
                    subset['B7'] = pd.to_numeric(df_raw.iloc[:, 8], errors='coerce')
                else:
                    LottoLogger.silent("warn", "   ⚠️  Only 6 balls detected. Generating unique 7th ball per row.")
                    b7_values = []
                    for _, row in subset.iterrows():
                        row_balls = [row[f'B{j}'] for j in range(1, 7)]
                        b7_values.append(self._generate_unique_7th_ball(row_balls, self.config.max_number))
                    subset['B7'] = b7_values

                try:
                    if df_raw.shape[1] > bets_idx:
                        subset['Bets'] = pd.to_numeric(
                            df_raw.iloc[:, bets_idx], errors='coerce'
                        ).fillna(0)
                    else:
                        subset['Bets'] = 0
                    if df_raw.shape[1] > winners_idx:
                        subset['Winners'] = pd.to_numeric(
                            df_raw.iloc[:, winners_idx], errors='coerce'
                        ).fillna(0)
                    else:
                        subset['Winners'] = 0
                except Exception:
                    subset['Bets'] = 0
                    subset['Winners'] = 0

                clean_df = subset.dropna(subset=[f'B{i}' for i in range(1, 8)]).copy()
                if not clean_df.empty:
                    all_draws.append(clean_df)
                    LottoLogger.silent("success", f"   ✅ Processed {len(clean_df)} draws.")

            except Exception as e:
                LottoLogger.error(f"❌ Error processing {os.path.basename(file)}: {e}")

        if not all_draws:
            LottoLogger.error("❌ No data could be loaded.")
            return False

        self.df = pd.concat(all_draws, ignore_index=True).sort_values('Date')
        self.raw_data = self.df[
            [f'B{i}' for i in range(1, self.config.total_balls + 1)]
        ].values.astype(int)
        self.meta_data = self.df[['Bets', 'Winners']].values

        self.binary_data = np.zeros((len(self.raw_data), self.config.max_number))
        for i, draw in enumerate(self.raw_data):
            for ball in draw:
                if 1 <= ball <= self.config.max_number:
                    self.binary_data[i, ball - 1] = 1.0

        self._loaded = True
        LottoLogger.silent("success", f"🎰 Dataset: {self.binary_data.shape[0]} draws loaded.")
        return True

    def get_data(self):
        return self.binary_data, self.raw_data, self.meta_data

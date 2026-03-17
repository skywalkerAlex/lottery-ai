import os
import glob
import numpy as np
import pandas as pd

from ..utils.logger import JokerLogger


class DataLoader:
    def __init__(self, config):
        self.config = config
        self.df = None
        self.main_raw = None
        self.main_binary = None
        self.joker_raw = None
        self.joker_binary = None
        self.meta_data = None
        self._loaded = False

    def _find_joker_column(self, df_raw, first_data_row):
        """Detect which column holds the Joker number (1-20)."""
        for col_idx in [7, 8]:
            if df_raw.shape[1] <= col_idx:
                continue
            vals = pd.to_numeric(df_raw.iloc[first_data_row:, col_idx], errors='coerce')
            valid = vals.dropna()
            if len(valid) == 0:
                continue
            in_range = valid.between(1, self.config.joker_max_number).mean()
            if in_range > 0.8:
                return col_idx
        return 7

    def _find_first_data_row(self, df_raw):
        """Find the first row that contains actual draw data."""
        for i in range(min(10, len(df_raw))):
            val = pd.to_numeric(df_raw.iloc[i, 2], errors='coerce')
            if not pd.isna(val) and 1 <= val <= self.config.main_max_number:
                return i
        return 4

    def load(self):
        if self._loaded:
            return True

        JokerLogger.silent("section", "DATA INGESTION & TRANSFORMATION")
        folder = self.config.data_folder
        files = glob.glob(os.path.join(folder, "*.xlsx"))
        if not files:
            JokerLogger.error(f"No .xlsx files found in folder: {folder}")
            return False

        all_draws = []
        for file in sorted(files):
            try:
                JokerLogger.silent("info", f"📂 Inspecting: {os.path.basename(file)}")
                df_raw = pd.read_excel(file, header=None)
                if df_raw.empty:
                    continue

                first_data = self._find_first_data_row(df_raw)
                df_data = df_raw.iloc[first_data:].reset_index(drop=True)

                if len(df_data) == 0:
                    continue

                dates = pd.to_datetime(df_data.iloc[:, 1], dayfirst=True, errors='coerce')
                if dates.isna().any():
                    dates_list = dates.tolist()
                    for i in range(len(dates_list)):
                        if pd.isna(dates_list[i]):
                            if i > 0:
                                dates_list[i] = dates_list[i - 1] + pd.Timedelta(days=7)
                            else:
                                dates_list[i] = pd.Timestamp.now()
                    dates = pd.Series(dates_list)

                joker_col = self._find_joker_column(df_raw, first_data)
                JokerLogger.silent("info", f"   🃏 Joker column detected at index {joker_col}")

                subset = pd.DataFrame({'Date': dates})
                for i in range(5):
                    subset[f'B{i + 1}'] = pd.to_numeric(df_data.iloc[:, 2 + i], errors='coerce')

                subset['Joker'] = pd.to_numeric(
                    df_data.iloc[:, joker_col], errors='coerce')

                bets_col = joker_col + 1
                try:
                    if df_data.shape[1] > bets_col:
                        bets_str = df_data.iloc[:, bets_col].astype(str).str.replace(
                            r'[\.,]', '', regex=True)
                        subset['Bets'] = pd.to_numeric(bets_str, errors='coerce').fillna(0)
                    else:
                        subset['Bets'] = 0
                    subset['Winners'] = 0
                except Exception:
                    subset['Bets'] = 0
                    subset['Winners'] = 0

                ball_cols = [f'B{i}' for i in range(1, 6)] + ['Joker']
                clean_df = subset.dropna(subset=ball_cols).copy()

                for col in [f'B{i}' for i in range(1, 6)]:
                    vals = clean_df[col]
                    clean_df = clean_df[vals.between(1, self.config.main_max_number)]

                clean_df = clean_df[
                    clean_df['Joker'].between(1, self.config.joker_max_number)]

                if not clean_df.empty:
                    all_draws.append(clean_df)
                    JokerLogger.silent("success", f"   ✅ Processed {len(clean_df)} draws.")

            except Exception as e:
                JokerLogger.error(f"❌ Error processing {os.path.basename(file)}: {e}")

        if not all_draws:
            JokerLogger.error("❌ No data could be loaded.")
            return False

        self.df = pd.concat(all_draws, ignore_index=True).sort_values('Date')

        self.main_raw = self.df[
            [f'B{i}' for i in range(1, 6)]
        ].values.astype(int)

        self.joker_raw = self.df['Joker'].values.astype(int).reshape(-1, 1)

        self.main_binary = np.zeros((len(self.main_raw), self.config.main_max_number))
        for i, draw in enumerate(self.main_raw):
            for ball in draw:
                if 1 <= ball <= self.config.main_max_number:
                    self.main_binary[i, ball - 1] = 1.0

        self.joker_binary = np.zeros((len(self.joker_raw), self.config.joker_max_number))
        for i, jk in enumerate(self.joker_raw):
            val = jk[0]
            if 1 <= val <= self.config.joker_max_number:
                self.joker_binary[i, val - 1] = 1.0

        self.meta_data = self.df[['Bets', 'Winners']].values
        self._loaded = True

        JokerLogger.silent("success",
                           f"🃏 Dataset: {self.main_binary.shape[0]} draws loaded "
                           f"(5 from 1-{self.config.main_max_number} + Joker from 1-{self.config.joker_max_number}).")
        return True

    def get_main_data(self):
        return self.main_binary, self.main_raw, self.meta_data

    def get_joker_data(self):
        return self.joker_binary, self.joker_raw, self.meta_data

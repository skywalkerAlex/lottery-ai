import numpy as np


class FeatureEngineer:
    def __init__(self, config):
        self.config = config

    def compute_all(self, binary_data, raw_data):
        gap_matrix = self._gap_matrix(raw_data)
        freq_matrix = self._frequency_matrix(binary_data, window=50)
        current_gaps = self._current_gaps(raw_data)
        hot_cold = self._hot_cold_scores(binary_data, recent_window=20)
        draw_stats = self._draw_statistics(raw_data)

        gap_max = np.max(gap_matrix) + 1e-9
        gap_norm = gap_matrix / gap_max
        enriched = np.concatenate([binary_data, gap_norm, freq_matrix], axis=1)

        return {
            'gap_matrix': gap_matrix,
            'freq_matrix': freq_matrix,
            'current_gaps': current_gaps,
            'hot_cold': hot_cold,
            'draw_stats': draw_stats,
            'enriched_data': enriched,
        }

    def _gap_matrix(self, raw_data):
        n_draws = len(raw_data)
        max_num = self.config.max_number
        gaps = np.zeros((n_draws, max_num))
        last_seen = np.full(max_num, -1)

        for i, draw in enumerate(raw_data):
            for num_idx in range(max_num):
                if last_seen[num_idx] >= 0:
                    gaps[i, num_idx] = i - last_seen[num_idx]
                else:
                    gaps[i, num_idx] = i + 1
            for ball in draw:
                if 1 <= ball <= max_num:
                    last_seen[ball - 1] = i
        return gaps

    def _frequency_matrix(self, binary_data, window=50):
        n_draws = len(binary_data)
        max_num = self.config.max_number
        freq = np.zeros((n_draws, max_num))
        for i in range(n_draws):
            start = max(0, i - window + 1)
            freq[i] = binary_data[start:i + 1].sum(axis=0) / (i - start + 1)
        return freq

    def _current_gaps(self, raw_data):
        max_num = self.config.max_number
        gaps = np.zeros(max_num)
        for num_idx in range(max_num):
            found = False
            for i in range(len(raw_data) - 1, -1, -1):
                if (num_idx + 1) in raw_data[i]:
                    gaps[num_idx] = len(raw_data) - 1 - i
                    found = True
                    break
            if not found:
                gaps[num_idx] = len(raw_data)
        return gaps

    def _hot_cold_scores(self, binary_data, recent_window=20):
        if len(binary_data) < recent_window:
            recent_window = len(binary_data)
        recent = binary_data[-recent_window:].sum(axis=0) / recent_window
        overall = binary_data.sum(axis=0) / len(binary_data)
        return recent - overall

    def _draw_statistics(self, raw_data):
        stats = []
        for draw in raw_data:
            s = sorted(draw)
            stats.append([
                sum(s),
                s[-1] - s[0],
                sum(1 for x in s if x % 2 == 1),
                sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)
            ])
        return np.array(stats)

import numpy as np
import pytest


@pytest.fixture
def sample_raw_data():
    """Synthetic raw draw data: 50 draws of 7 balls each (values 1-49)."""
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(50):
        draws.append(sorted(rng.choice(range(1, 50), size=7, replace=False)))
    return np.array(draws)


@pytest.fixture
def sample_binary_data(sample_raw_data):
    """Binary encoding of sample_raw_data (shape 50x49)."""
    binary = np.zeros((len(sample_raw_data), 49))
    for i, draw in enumerate(sample_raw_data):
        for ball in draw:
            if 1 <= ball <= 49:
                binary[i, ball - 1] = 1.0
    return binary


@pytest.fixture
def sample_meta_data(sample_raw_data):
    """Synthetic meta data (Bets, Winners) matching draw count."""
    rng = np.random.default_rng(42)
    n = len(sample_raw_data)
    return np.column_stack([
        rng.integers(100000, 500000, size=n),
        rng.integers(0, 5, size=n),
    ]).astype(float)


@pytest.fixture
def joker_raw_data():
    """Synthetic Joker main draws: 50 draws of 5 balls (1-45)."""
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(50):
        draws.append(sorted(rng.choice(range(1, 46), size=5, replace=False)))
    return np.array(draws)


@pytest.fixture
def joker_binary_data(joker_raw_data):
    binary = np.zeros((len(joker_raw_data), 45))
    for i, draw in enumerate(joker_raw_data):
        for ball in draw:
            if 1 <= ball <= 45:
                binary[i, ball - 1] = 1.0
    return binary


@pytest.fixture
def joker_raw_single():
    """Synthetic Joker number draws: 50 draws of 1 ball (1-20)."""
    rng = np.random.default_rng(42)
    return rng.integers(1, 21, size=(50, 1))


@pytest.fixture
def joker_binary_single(joker_raw_single):
    binary = np.zeros((len(joker_raw_single), 20))
    for i, draw in enumerate(joker_raw_single):
        val = draw[0]
        if 1 <= val <= 20:
            binary[i, val - 1] = 1.0
    return binary

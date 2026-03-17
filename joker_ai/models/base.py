from abc import ABC, abstractmethod


class BaseModel(ABC):
    def __init__(self, config, max_number, total_balls):
        self.config = config
        self.max_number = max_number
        self.total_balls = total_balls

    @abstractmethod
    def compute_probabilities(self, binary_data, raw_data, meta_data, features):
        """Return probability array of shape (max_number,)."""
        pass

    @property
    @abstractmethod
    def name(self):
        pass

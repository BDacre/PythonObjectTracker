from abc import ABC, abstractmethod


class Tracker(ABC):
    def __init__(self, max_appearances: int = 5, threshold: int = 3) -> None:
        self.tolerance
        self.active
        self.appearances
        self.threshold = threshold
        self.max_appearances = max_appearances

    @abstractmethod
    def update(self):
        raise NotImplementedError

    @abstractmethod
    def compare():
        raise NotImplementedError
from abc import ABC, abstractmethod


class Tracker(ABC):
    def __init__(self) -> None:
        self.tolerance
        self.active
        self.appearances
        self.threshold

    @abstractmethod
    def update(self):
        raise NotImplementedError

    @abstractmethod
    def compare():
        raise NotImplementedError
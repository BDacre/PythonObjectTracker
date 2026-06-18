from abc import ABC, abstractmethod


class Tracker(ABC):
    """Tracks a single detection across frames using appearance hysteresis.

    A tracked object must be seen for ``threshold`` consecutive frames before it
    becomes ``active``. Each frame it is seen increments its appearance count (up
    to ``max_appearances``); each frame it is missed decrements the count. When
    the count drops below 1 the owning detector should drop the tracker.

    Subclasses only need to implement :meth:`compare`, which decides whether a
    new detection refers to the same object as the one being tracked.
    """

    def __init__(self, detection, max_appearances: int = 5, threshold: int = 3) -> None:
        self.detection = detection
        self.active: bool = False
        self.appearances: int = 1
        self.threshold: int = threshold
        self.max_appearances: int = max_appearances

    def update(self, found: bool, new_detection=None) -> None:
        """Advance the state machine for one frame.

        Args:
            found: Whether the tracked object was detected this frame.
            new_detection: The fresh detection to adopt when ``found`` is True.
        """
        if found:
            if new_detection is not None:
                self.detection = new_detection
            if self.appearances < self.max_appearances:
                self.appearances += 1
            self.active = self.appearances >= self.threshold
        else:
            self.appearances -= 1

    @abstractmethod
    def compare(self, new_detection) -> bool:
        """Return True if ``new_detection`` is the same object as this tracker's."""
        raise NotImplementedError

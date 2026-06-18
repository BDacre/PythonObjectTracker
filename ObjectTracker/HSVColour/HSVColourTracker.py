from ObjectTracker.Tracker import Tracker
from .ColourDetection import HSVColourDetection


class HSVColourTracker(Tracker):

    def __init__(self, detection: HSVColourDetection, max_appearances: int = 5, threshold: int = 3) -> None:
        super().__init__(detection, max_appearances, threshold)
        self.id = detection.id

    def compare(self, new_detection: HSVColourDetection) -> bool:
        # Check if the detection has the same ID
        return self.detection.id == new_detection.id

    @property
    def center(self):
        """Get the center point from the detection."""
        return self.detection.center if self.detection else None

    @property
    def centre(self):
        """Get the centre point from the detection (alias for center)."""
        return self.detection.centre if self.detection else None

    @property
    def bounding_box(self):
        """Get the bounding box from the detection."""
        return self.detection.bounding_box if self.detection else None

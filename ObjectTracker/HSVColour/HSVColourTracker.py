import os.path
import cv2
import numpy as np

from ObjectTracker.Tracker import Tracker
from .ColourDetection import HSVColourDetection


class HSVColourTracker(Tracker):
    MAX_APPEARANCES = 5

    def __init__(self, detection: HSVColourDetection) -> None:

        self.detection: HSVColourDetection = detection
        self.active = False
        self.appearances = 1
        self.threshold = 3
        self.id = detection.id

    def update(self, found, new_detection=None):

        if found:
            self.detection = new_detection
            if self.appearances < self.MAX_APPEARANCES:
                self.appearances += 1

            if self.appearances >= self.threshold:
                self.active = True
            else:
                self.active = False

        if not found:
            self.appearances -= 1

    def compare(self, new_detection: HSVColourDetection):
        # Check if the detection has the same ID
        if self.detection.id == new_detection.id:
            return True

        else:
            return False
    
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
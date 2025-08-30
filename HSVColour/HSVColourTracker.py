import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from Tracker import Tracker
from .ColourDetection import ColourDetection


class HSVColourTracker(Tracker):
    MAX_APPEARANCES = 5

    def __init__(self, detection) -> None:

        self.detection: ColourDetection = detection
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

    def compare(self, new_detection: ColourDetection):
        # Check if the detection has the same ID
        if self.detection.id == new_detection.id:
            return True

        else:
            return False
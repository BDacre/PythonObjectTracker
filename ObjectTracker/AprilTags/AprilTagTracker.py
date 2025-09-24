import pupil_apriltags
from ObjectTracker.Tracker import Tracker
from .AprilTagDetection import AprilTagDetection


class AprilTagTracker(Tracker):
    def __init__(self, detection: AprilTagDetection, max_appearances: int = 5, threshold: int = 3) -> None:

        self.detection: AprilTagDetection = detection
        self.tolerance = 50
        self.active = False
        self.appearances = 1
        self.threshold = 3
        self.max_appearances = 5

    def update(self, found, new_tag=None):

        if found:
            self.detection = new_tag
            if self.appearances < self.max_appearances:
                self.appearances += 1

            if self.appearances >= self.threshold:
                self.active = True
            else:
                self.active = False

        if not found:
            self.appearances -= 1

    def compare(self, new_tag: AprilTagDetection):
        # Check if the tag has the same ID
        if self.detection.tag_id == new_tag.tag_id:
            return True

        else:
            return False
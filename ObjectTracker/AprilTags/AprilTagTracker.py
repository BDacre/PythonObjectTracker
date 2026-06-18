from ObjectTracker.Tracker import Tracker
from .AprilTagDetection import AprilTagDetection


class AprilTagTracker(Tracker):
    def __init__(self, detection: AprilTagDetection, max_appearances: int = 5, threshold: int = 3) -> None:
        super().__init__(detection, max_appearances, threshold)

    def compare(self, new_tag: AprilTagDetection) -> bool:
        # Check if the tag has the same ID
        return self.detection.tag_id == new_tag.tag_id

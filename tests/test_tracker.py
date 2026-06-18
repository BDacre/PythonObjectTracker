"""Tests for the tracker state machine (appearance hysteresis)."""
import uuid

from ObjectTracker.HSVColour.ColourDetection import HSVColourDetection
from ObjectTracker.HSVColour.HSVColourTracker import HSVColourTracker
from ObjectTracker.AprilTags.AprilTagDetection import AprilTagDetection
from ObjectTracker.AprilTags.AprilTagTracker import AprilTagTracker


def make_hsv_detection(detection_id=None):
    detection = HSVColourDetection()
    detection.id = detection_id if detection_id is not None else str(uuid.uuid4())
    detection.center = [10, 10]
    return detection


def make_apriltag_detection(tag_id=1):
    detection = AprilTagDetection()
    detection.tag_id = tag_id
    return detection


# --- HSVColourTracker characterization ---

def test_new_tracker_starts_inactive_with_one_appearance():
    tracker = HSVColourTracker(make_hsv_detection(), max_appearances=5, threshold=3)
    assert tracker.appearances == 1
    assert tracker.active is False


def test_update_found_activates_once_threshold_reached():
    tracker = HSVColourTracker(make_hsv_detection(), max_appearances=5, threshold=3)
    # starts at 1 appearance, inactive
    tracker.update(True, make_hsv_detection())  # 2
    assert tracker.active is False
    tracker.update(True, make_hsv_detection())  # 3 -> threshold reached
    assert tracker.active is True


def test_appearances_capped_at_max():
    tracker = HSVColourTracker(make_hsv_detection(), max_appearances=3, threshold=2)
    for _ in range(10):
        tracker.update(True, make_hsv_detection())
    assert tracker.appearances == 3


def test_update_not_found_decrements_appearances():
    tracker = HSVColourTracker(make_hsv_detection(), max_appearances=5, threshold=2)
    tracker.update(True, make_hsv_detection())  # 2
    tracker.update(False)  # 1
    assert tracker.appearances == 1


def test_compare_matches_same_id():
    detection = make_hsv_detection("shared-id")
    tracker = HSVColourTracker(detection, max_appearances=5, threshold=3)
    assert tracker.compare(make_hsv_detection("shared-id")) is True
    assert tracker.compare(make_hsv_detection("other-id")) is False


# --- AprilTagTracker characterization + regression ---

def test_apriltag_compare_by_tag_id():
    tracker = AprilTagTracker(make_apriltag_detection(7), max_appearances=5, threshold=3)
    assert tracker.compare(make_apriltag_detection(7)) is True
    assert tracker.compare(make_apriltag_detection(8)) is False


def test_apriltag_tracker_respects_threshold_param():
    # Regression for bug: AprilTagTracker previously hardcoded threshold=3,
    # ignoring the constructor argument.
    tracker = AprilTagTracker(make_apriltag_detection(1), max_appearances=5, threshold=2)
    assert tracker.threshold == 2
    tracker.update(True, make_apriltag_detection(1))  # appearances 1 -> 2 >= threshold
    assert tracker.active is True


def test_apriltag_tracker_respects_max_appearances_param():
    # Regression for bug: AprilTagTracker previously hardcoded max_appearances=5.
    tracker = AprilTagTracker(make_apriltag_detection(1), max_appearances=2, threshold=1)
    for _ in range(10):
        tracker.update(True, make_apriltag_detection(1))
    assert tracker.appearances == 2

"""Tests for HSVColourDetector frame-to-frame logic that needs no camera hardware:
id assignment (IoU + radius) and dead-tracker pruning."""
import uuid

from ObjectTracker.HSVColour.ColourDetection import HSVColourDetection
from ObjectTracker.HSVColour.HSVColourDetector import HSVColourDetector
from ObjectTracker.HSVColour.HSVColourTracker import HSVColourTracker


class StubCam:
    """Minimal camera stand-in: the detector only calls these two at construction."""

    def get_principal_point(self):
        return (320.0, 240.0)

    def get_focal_length(self):
        return (600.0, 600.0)


def make_detector():
    return HSVColourDetector(StubCam(), colour_to_detect="RED")


def make_detection(bbox=(0, 0, 10, 10), centre=(5, 5), detection_id=None):
    detection = HSVColourDetection()
    detection.bounding_box = bbox
    detection.center = list(centre)
    detection.centre = list(centre)
    detection.area = bbox[2] * bbox[3]
    if detection_id is not None:
        detection.id = detection_id
    return detection


def wrap_as_tracker(detection):
    return HSVColourTracker(detection, max_appearances=5, threshold=3)


# --- _assign_ids: IoU ---

def test_assign_ids_new_uuid_when_no_previous():
    detector = make_detector()
    detections = [make_detection(), make_detection()]
    result = detector._assign_ids(detections, [], iou_threshold=0.1)
    ids = [d.id for d in result]
    assert all(i is not None for i in ids)
    assert len(set(ids)) == 2  # unique


def test_assign_ids_iou_match_keeps_previous_id():
    detector = make_detector()
    previous = [wrap_as_tracker(make_detection(bbox=(0, 0, 10, 10), detection_id="keep-me"))]
    # heavily overlapping current detection
    current = [make_detection(bbox=(1, 1, 10, 10))]
    result = detector._assign_ids(current, previous, iou_threshold=0.1)
    assert result[0].id == "keep-me"


def test_assign_ids_iou_no_overlap_gets_new_id():
    detector = make_detector()
    previous = [wrap_as_tracker(make_detection(bbox=(0, 0, 10, 10), detection_id="old"))]
    current = [make_detection(bbox=(500, 500, 10, 10))]
    result = detector._assign_ids(current, previous, iou_threshold=0.1)
    assert result[0].id != "old"
    assert result[0].id is not None


# --- _assign_ids: radius ---

def test_assign_ids_radius_match_keeps_previous_id():
    detector = make_detector()
    detector.tracking_method_radius(radius_threshold=50)
    previous = [wrap_as_tracker(make_detection(centre=(100, 100), detection_id="near"))]
    current = [make_detection(centre=(105, 102))]
    result = detector._assign_ids(current, previous, iou_threshold=0.1)
    assert result[0].id == "near"


def test_assign_ids_radius_far_gets_new_id():
    detector = make_detector()
    detector.tracking_method_radius(radius_threshold=50)
    previous = [wrap_as_tracker(make_detection(centre=(100, 100), detection_id="far"))]
    current = [make_detection(centre=(400, 400))]
    result = detector._assign_ids(current, previous, iou_threshold=0.1)
    assert result[0].id != "far"


# --- pruning dead trackers (regression for list-mutation-during-iteration bug) ---

def test_prune_removes_all_dead_trackers():
    detector = make_detector()
    live = wrap_as_tracker(make_detection(detection_id="live"))
    dead1 = wrap_as_tracker(make_detection(detection_id="dead1"))
    dead2 = wrap_as_tracker(make_detection(detection_id="dead2"))
    dead1.appearances = 0
    dead2.appearances = 0
    detector._tracked_objects = [dead1, dead2, live]
    detector._tracked_ids = ["dead1", "dead2", "live"]

    detector._prune_dead_trackers()

    assert detector._tracked_objects == [live]
    assert detector._tracked_ids == ["live"]

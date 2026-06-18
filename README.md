# ObjectTracker

A Python computer-vision library for real-time detection and tracking of objects
from a calibrated camera. It ships two detection pipelines that share a common
abstraction layer:

- **AprilTags** — tag detection and 6-DOF pose estimation via
  [`pupil-apriltags`](https://github.com/pupil-labs/apriltags).
- **HSV colour** — colour-threshold blob detection via OpenCV.

Both pipelines produce `Detection` objects and run them through an
appearance-hysteresis tracker: an object must be seen for a configurable number
of consecutive frames before it becomes *active*, and is dropped after it stops
being seen. This suppresses one-frame false positives.

## Installation

```bash
pip install -e .
# for the test suite:
pip install -e .[dev]
```

Requires Python 3.6+. Core dependencies: `opencv-python`, `pupil-apriltags`,
`numpy`, `scipy`.

## Camera calibration

Both detectors take a `CameraControl`, which loads pre-computed intrinsics
(camera matrix + distortion) from a directory and undistorts frames on read:

```python
from ObjectTracker.CameraControl import CameraControl

cam = CameraControl(camera_index=0, calibration_dir="path/to/CalibrationCoefficients")
cam.calibrate_camera(None)  # loads camera_matrix.txt / distortion_matrix.txt
```

Calibration coefficients are generated with the helpers in
[`Calibration/calibrate.py`](Calibration/calibrate.py) (`calibrate`,
`saveCoefficients`).

## Usage

### AprilTags

```python
from ObjectTracker.AprilTags.AprilTagDetector import AprilTagDetector

detector = AprilTagDetector(cam, tag_families="tag36h11", tag_size=0.07)

while True:
    detector.detect()
    for tag in detector.get_active_tags():
        print(tag.tag_id, tag.center, tag.pose_t)
```

### HSV colour

```python
from ObjectTracker.HSVColour.HSVColourDetector import HSVColourDetector

detector = HSVColourDetector(cam, colour_to_detect="RED", area_detected_object=600)
detector.tracking_method_radius(radius_threshold=100)  # or .tracking_method_iou(...)

while True:
    detector.detect()
    for obj in detector.get_active_objects():
        print(obj.id, obj.center, obj.bounding_box)
    largest = detector.get_largest_object()
```

Runnable end-to-end demos (with on-screen visualisation) live in
[`examples/`](examples/), e.g. `TestScript-AprilTag.py` and `TestScript-HSV.py`.

## Tracker tuning

Both detectors accept `tracker_max_appearances` (cap on the appearance counter)
and `tracker_appearance_threshold` (frames required before *active*). These are
forwarded to each per-object tracker.

## Shared list

A `shared_list` can be passed to one or more detectors (e.g. a
`multiprocessing.Manager().list()`) so several detectors publish into one place.
Each `detect()` call **appends** the frame's active detections, so the list grows
unbounded — the consumer is responsible for draining it.

## Tests

```bash
python -m pytest tests/
```

The suite covers the camera-free logic: the tracker state machine, frame-to-frame
ID assignment (IoU and radius), and dead-tracker pruning.

from ObjectTracker.HSVColour.HSVColourDetector import HSVColourDetector
from ObjectTracker.CameraControl import CameraControl
from ObjectTracker.Visualization import CORNER_COLOR, plotPoint, plotText, CENTER_COLOR, BOUNDING_BOX_COLOR, plotBoundingBox
import cv2
import os


COLOUR = "RED"
EXIT_KEY = ord('q')

CAMERA_INDEX = 1
CAMERA_CALIBRATION_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Calibration", "Cameras", "USB8MP02G", "CalibrationCoefficients")
CAMERA_EXPOSURE = 1/4

COLOUR_DICT = {
    # Threshold for detecting certain colours in HSV space
    "BLUE": [[(97, 150, 90), (120, 255, 255)]], #"BLUE": [[(105, 75, 30), (130, 255, 255)]],
    "RED": [[(0, 100, 120), (7, 255, 255)], [(165, 100, 120), (180, 255, 255)]],
    "GREEN": [[(36, 25, 25), (70, 255, 255)]],
    "ORANGE": [[(5, 50, 50), (15, 255, 255)]]
}

AREA_DETECTED_OBJECT = 600

SHOW_MASKED_IMAGE = True

RADIUS_TRACKING = True
RADIUS_THRESHOLD = 100

LIST = []

cam = CameraControl(CAMERA_INDEX, CAMERA_CALIBRATION_DIR)
cam.calibrate_camera(CAMERA_CALIBRATION_DIR)
cam.set_camera_exposure_properties(CAMERA_EXPOSURE)
detector = HSVColourDetector(cam, COLOUR, COLOUR_DICT, LIST, AREA_DETECTED_OBJECT)
detector.show_masked_image(SHOW_MASKED_IMAGE)
if RADIUS_TRACKING:
    detector.tracking_method_radius(RADIUS_THRESHOLD)


looping = True
while looping:

    detector.detect()

    frame = detector.cam.frame

    for object in detector._active_objects:
        print("id: %s, center: %s" % (object.id, object.center))

        # Draw center point
        frame = plotPoint(frame, object.center, CENTER_COLOR)
        frame = plotText(frame, object.center, CENTER_COLOR, object.id)

        # Draw bounding box
        frame = plotBoundingBox(frame, object.bounding_box, BOUNDING_BOX_COLOR, thickness=2)

    cv2.imshow(f'Frame', frame)

    key = cv2.waitKey(100)


    if key == EXIT_KEY:
        looping = False



# loop over; clean up and dump the last updated frame for convenience of debugging

cv2.destroyAllWindows()
cam.close_camera()

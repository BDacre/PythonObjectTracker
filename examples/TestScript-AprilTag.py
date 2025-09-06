from ObjectTracker.AprilTags.AprilTagDetector import AprilTagDetector
from ObjectTracker.CameraControl import CameraControl
from ObjectTracker.Visualization import CORNER_COLOR, plotPoint, plotText, CENTER_COLOR
import cv2
import os



TAG_FAMILY = "tag36h11"
TAG_SIZE = 0.07

EXIT_KEY = ord('q')

CAMERA_INDEX = 1
CAMERA_CALIBRATION_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Calibration", "Cameras", "USB8MP02G", "CalibrationCoefficients")
CAMERA_EXPOSURE = 1/32

LIST = []

cam = CameraControl(CAMERA_INDEX, CAMERA_CALIBRATION_DIR)
cam.calibrate_camera(CAMERA_CALIBRATION_DIR)
#cam.set_camera_exposure_time(CAMERA_EXPOSURE)

DETECTOR_PARAMS = {
    "quad_decimate": 2.0,
    "quad_sigma": 0.0,
    "refine_edges": 1,
    "decode_sharpening": 0.5,
    "debug": 0
}

detector = AprilTagDetector(cam, LIST, tag_families=TAG_FAMILY, tag_size=TAG_SIZE, detector_params=DETECTOR_PARAMS)

looping = True

while looping:

    detector.detect()

    frame = detector.cam.frame


    for tag in detector._active_tags:
        print("tag_id: %s, center: %s, pose_R: %s, pose_t: %s" % (tag.tag_id, tag.center, tag.pose_R, tag.pose_t))


        frame = plotPoint(frame, tag.center, CENTER_COLOR)
        frame = plotText(frame, tag.center, CENTER_COLOR, tag.tag_id)

        for corner in tag.corners:

            frame = plotPoint(frame, corner, CORNER_COLOR)

    
        plotPoint(frame, tag.center, colour=(0, 255, 0))
        plotText(frame, tag.center, colour=(0, 255, 0), text=f"ID: {tag.tag_id}")

    cv2.imshow(f'Frame', frame)

    key = cv2.waitKey(100)


    if key == EXIT_KEY:
        looping = False



# loop over; clean up and dump the last updated frame for convenience of debugging

cv2.destroyAllWindows()
cam.close_camera()

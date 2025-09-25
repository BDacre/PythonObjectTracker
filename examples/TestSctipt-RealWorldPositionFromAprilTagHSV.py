from ObjectTracker.AprilTags.AprilTagDetector import AprilTagDetector
from ObjectTracker.HSVColour.HSVColourDetector import HSVColourDetector
from ObjectTracker.HSVColour.Homeography import calculate_homography, pixel_to_real_world
from ObjectTracker.CameraControl import CameraControl
from ObjectTracker.Visualization import CORNER_COLOR, plotPoint, plotText, CENTER_COLOR, BOUNDING_BOX_COLOR, plotBoundingBox
import cv2
import os
from PhysicalLocations import FIXED_TAGS, FIXED_TAGS_REAL_WORLD_POSITIONS

TARGET_TAGS = [4]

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

COLOUR = "BLUE"
AREA_DETECTED_OBJECT = 600
COLOUR_DICT = {
    # Threshold for detecting certain colours in HSV space
    "BLUE": [[(97, 150, 90), (120, 255, 255)]], #"BLUE": [[(105, 75, 30), (130, 255, 255)]],
    "RED": [[(0, 100, 120), (7, 255, 255)], [(165, 100, 120), (180, 255, 255)]],
    "GREEN": [[(36, 25, 25), (70, 255, 255)]],
    "ORANGE": [[(5, 50, 50), (15, 255, 255)]]
}


detector = AprilTagDetector(cam, LIST, tag_families=TAG_FAMILY, tag_size=TAG_SIZE, detector_params=DETECTOR_PARAMS)
hsv_colour_detector = HSVColourDetector(cam, COLOUR, COLOUR_DICT, LIST, AREA_DETECTED_OBJECT)

homography_matrix = None

looping = True
while looping:

    detector.detect()
    active_tags = detector.get_active_tags()
    frame = detector.cam.frame
    
    # Separate reference and target tags
    reference_tags = {}
    
    for tag in active_tags:
        if tag.tag_id in FIXED_TAGS:
            reference_tags[tag.tag_id] = tag

        #Visualize the tags
        frame = plotPoint(frame, tag.center, CENTER_COLOR)
        frame = plotText(frame, tag.center, CENTER_COLOR, tag.tag_id)

        for corner in tag.corners:
            frame = plotPoint(frame, corner, CORNER_COLOR)

        plotPoint(frame, tag.center, colour=(0, 255, 0))
    
    # Compute homography from visible static tags (need at least 4)

    if len(reference_tags) >= 4:
        marker_centre_points = []
        marker_coordinates = []
        for tag_id in FIXED_TAGS:
            if tag_id in reference_tags:
                tag = reference_tags[tag_id]
                marker_centre_points.append(tuple(tag.center))
                world_xyz = FIXED_TAGS_REAL_WORLD_POSITIONS[tag_id]
                marker_coordinates.append((float(world_xyz[0]), float(world_xyz[1])))
        if len(marker_centre_points) >= 4:
            homography_matrix = calculate_homography(marker_centre_points, marker_coordinates)
        else:
            if homography_matrix is not None:
                print("Not enough reference tags to calculate homography, using previous homography matrix")

    # Run HSV detector
    hsv_colour_detector.detect()
    active_objects = hsv_colour_detector.get_active_objects()

    for obj in active_objects:
        # Draw HSV detection overlays
        frame = plotPoint(frame, obj.center, CENTER_COLOR)
        #frame = plotText(frame, obj.center, CENTER_COLOR, obj.id)
        frame = plotBoundingBox(frame, obj.bounding_box, BOUNDING_BOX_COLOR, thickness=2)

        # If homography available, map to world XY
        if homography_matrix is not None:
            world_xy = pixel_to_real_world(homography_matrix, obj.center)
            print(f"HSV {obj.id} world XY: x: {world_xy[0]:.4f}m, y: {world_xy[1]:.4f}m")
            plotText(frame, obj.center, colour=(0, 255, 0), text=f"LOC: {world_xy[0]:.2f}m, {world_xy[1]:.2f}m")
        else:
            print(f"HSV {obj.id} pixel: x: {obj.center[0]}, y: {obj.center[1]}")

    cv2.imshow('Frame', frame)

    key = cv2.waitKey(100)

    if key == EXIT_KEY:
        looping = False



# loop over; clean up and dump the last updated frame for convenience of debugging

cv2.destroyAllWindows()
cam.close_camera()

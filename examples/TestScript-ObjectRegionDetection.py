from ObjectTracker.AprilTags.AprilTagDetector import AprilTagDetector
from ObjectTracker.CameraControl import CameraControl
from ObjectTracker.Visualization import CORNER_COLOR, plotPoint, plotText, CENTER_COLOR
from RegionManager import Region #now its own repo
from PhysicalLocations import TILE_SPACERS, TILE_EDGE_TO_CENTER, MARKER_OFFSET, REGION_LOCATIONS, FIXED_TAGS, FIXED_TAGS_REAL_WORLD_POSITIONS
import cv2
import os
import numpy as np

REGIONS = {}
for label, location in REGION_LOCATIONS.items():
    REGIONS[label] = Region(label, location[0], location[1], location[2], location[3])

TARGET_TAGS = [4]

TAG_FAMILY = "tag36h11"
TAG_SIZE = 0.07

EXIT_KEY = ord('q')

CAMERA_INDEX = 1
CAMERA_CALIBRATION_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Calibration", "Cameras", "USB8MP02G", "CalibrationCoefficients")
CAMERA_EXPOSURE = 1/16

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
    active_tags = detector.get_active_tags()
    frame = detector.cam.frame
    
    # Separate reference and target tags
    reference_tags = {}
    target_tags = {}
    
    for tag in active_tags:
        if tag.tag_id in FIXED_TAGS:
            reference_tags[tag.tag_id] = tag
        elif tag.tag_id in TARGET_TAGS:
            target_tags[tag.tag_id] = tag

        #Visualize the tags
        frame = plotPoint(frame, tag.center, CENTER_COLOR)
        frame = plotText(frame, tag.center, CENTER_COLOR, tag.tag_id)

        for corner in tag.corners:
            frame = plotPoint(frame, corner, CORNER_COLOR)

        plotPoint(frame, tag.center, colour=(0, 255, 0))
        plotText(frame, tag.center, colour=(0, 255, 0), text=f"ID: {tag.tag_id}")
    
    # Get world positions for target tags
    for tag_id, tag in target_tags.items():
        # Camera-relative position 
        camera_pos = detector.get_tag_world_position(tag)
        if camera_pos:
            print(f"Tag {tag_id} camera position: x: {camera_pos[0]:.4f}m, y: {camera_pos[1]:.4f}m, z: {camera_pos[2]:.4f}m")
        else:
            print(f"Tag {tag_id} camera position: No pose data")
        
        # Map to world coordinate system (if enough reference tags)
        if len(reference_tags) >= 3:
            try:
                world_pos = detector.transform_to_world_coordinate_system(
                    tag, reference_tags, FIXED_TAGS_REAL_WORLD_POSITIONS
                )
                print(f"Tag {tag_id} world position: x: {world_pos[0]:.4f}m, y: {world_pos[1]:.4f}m, z: {world_pos[2]:.4f}m")
            except Exception as e:
                print(f"Could not transform to world coordinates: {e}")

        for region in REGIONS.values():
            if region.is_point_in_region(world_pos[0], world_pos[1]):
                print(f"Tag {tag_id} is in region {region.get_region_label()}")

    frame = detector.cam.frame
    cv2.imshow(f'Frame', frame)

    key = cv2.waitKey(100)

    if key == EXIT_KEY:
        looping = False



# loop over; clean up and dump the last updated frame for convenience of debugging

cv2.destroyAllWindows()
cam.close_camera()

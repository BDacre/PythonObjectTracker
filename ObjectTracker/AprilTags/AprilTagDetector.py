import logging
import cv2
import pupil_apriltags as pat
import numpy as np
from typing import List
from .AprilTagTracker import AprilTagTracker
from ObjectTracker.CameraControl import CameraControl
from ObjectTracker.Detector import Detector
from ObjectTracker.Detection import Detection
from .AprilTagDetection import AprilTagDetection
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

# Default minimum tag area (px^2) below which a detection is rejected.
DEFAULT_AREA_DETECTION_THRESHOLD = 200
# Tolerances on the homography bottom row (should be ~[0, 0, 1]) for an affine tag.
AFFINE_THRESHOLD = (0.1, 0.1, 0.1)

"""
AprilTagDetector is a class for detecting and tracking AprilTags in video frames. 
It uses the pupil_apriltags library for detection and provides functionality to filter, 
track, and manage detected tags.
Attributes:
    _cam (cv2.VideoCapture): The video capture object used to read frames from the camera.
    _detector (pat.Detector): The AprilTag detector instance.
    _camera_intrinsics (List): The camera intrinsic parameters [fx, fy, cx, cy].
    _tracked_tags (List[pat.Detection]): List of currently tracked tags.
    _tracked_ids (List[int]): List of IDs of currently tracked tags.
    _active_tags (List[pat.Detection]): List of active tags being tracked.
    _shared_list (multiprocessing.Manager().list): Shared list for inter-process communication.
    _tag_size (float): The size of the AprilTag in meters.
Methods:
    __init__(cam, shared_list, camera_intrinsics, tag_size):
        Initializes the AprilTagDetector with the given camera, shared list, camera intrinsics, and tag size.
    run():
        Continuously processes video frames to detect and track AprilTags.
    get_active_tags() -> List[pat.Detection]:
        Returns the list of currently active tags.
    _verify_affine_homography(tag):
        Verifies if the homography of a tag is affine.
    _verify_area(tag):
        Verifies if the area of a tag is within a valid range.
    _filter_tag(tag):
        Applies filtering criteria to determine if a tag should be tracked.
    _preprocess_image(image):
        Preprocesses an image by converting it to grayscale, applying Gaussian blur, and histogram equalization.
Parameters:
    cam (cv2.VideoCapture): 
        The video capture object used to read frames from the camera.
    shared_list (multiprocessing.Manager().list): 
        A shared list for inter-process communication to store active tags.
    max_tag_id (int): 
        The maximum ID of the AprilTags to detect. Helps to reduce false positives for unknown tags.
    tag_families (str): 
        The family of AprilTags to detect.
    camera_intrinsics (List[float]): 
        The camera intrinsic parameters [fx, fy, cx, cy].
        A list containing the camera intrinsic parameters [fx, fy, cx, cy].
        - fx: Focal length in the x direction (in pixels).
        - fy: Focal length in the y direction (in pixels).
        - cx: Principal point x-coordinate (in pixels).
        - cy: Principal point y-coordinate (in pixels).
    detector_params (dict): 
        The parameters for the detector.
        - quad_decimate: The decimation factor for the quad.
        - quad_sigma: The sigma for the quad.
        - refine_edges: The edge refinement factor.
        - decode_sharpening: The sharpening factor for the decoder.
        - debug: The debug flag.
    tag_size (float): 
        The physical size of the AprilTag in meters.
"""

class AprilTagDetector(Detector):
    def __init__(self, cam: CameraControl, shared_list:List[Detection] = None, tag_families: str = "tag16h5", 
                 tag_size: float = 0.025, max_tag_id: int = 30, estimate_tag_pose: bool = True, detector_params: dict = None, 
                 tracker_max_appearances: int = 5, tracker_appearance_threshold: int = 3) -> None:

        self.cam: CameraControl = cam
        self._cam_principal_point = cam.get_principal_point()
        self._cam_focal_length = cam.get_focal_length()
        self._camera_intrinsics = [self._cam_focal_length[0], self._cam_focal_length[1], self._cam_principal_point[0], self._cam_principal_point[1]]

        DEFAULT_DETECTOR_PARAMS = {
            "quad_decimate": 2.0,
            "quad_sigma": 0.0,
            "refine_edges": 1,
            "decode_sharpening": 0.25,
            "debug": 0
        }

        # Merge defaults with user params (user params take precedence)
        detector_params = {**DEFAULT_DETECTOR_PARAMS, **(detector_params or {})}

        self._detector = pat.Detector(
            families=tag_families,
            nthreads=1,
            quad_decimate=detector_params["quad_decimate"],
            quad_sigma=detector_params["quad_sigma"],
            refine_edges=detector_params["refine_edges"],
            decode_sharpening=detector_params["decode_sharpening"],
            debug=detector_params["debug"])

        self._tracked_tags: List[AprilTagTracker] = []
        self._tracked_ids: List[int] = []
        self._active_tags: List[AprilTagDetection] = []

        self.tracker_max_appearances = tracker_max_appearances
        self.tracker_appearance_threshold = tracker_appearance_threshold

        # NOTE: each detect() appends that frame's active detections to the shared
        # list; it grows unbounded, so the consumer is responsible for draining it.
        self._shared_list = shared_list if shared_list is not None else list() #if not provided, create an empty local list

        self._tag_size = tag_size #meters
        self._estimate_tag_pose = estimate_tag_pose

        #Filtering options
        self.area_detection_threshold = DEFAULT_AREA_DETECTION_THRESHOLD
        self.max_tag_id = max_tag_id

    # def start(self) -> None:
    #     self._process.start()

    def detect(self) -> None:
        success, frame = self.cam.read_frame()
        if not success:
            logger.warning("Failed to read frame from camera.")
            return

        processed_image = self._preprocess_image(frame)

        unfiltered_pat_tags = self._detector.detect(processed_image, estimate_tag_pose=self._estimate_tag_pose, camera_params=(self._camera_intrinsics), tag_size=(self._tag_size))
        unfiltered_tags = [AprilTagDetection().from_pupil_apriltags_detection(tag) for tag in unfiltered_pat_tags] #convert to AprilTagDetection class for cross compatibility with other detection classes

        #determine what detected tags to keep
        new_tags = list(filter(self._filter_tag, unfiltered_tags))

        
        #Check Tags that were previously tracked
        for tracked_tag in self._tracked_tags:
            found = False
            for current_tag in new_tags:
                if tracked_tag.compare(current_tag):
                    tracked_tag.update(True, current_tag)
                    found = True
                    break

            if not found:
                tracked_tag.update(False)

        for new_tag in new_tags:
            if new_tag.tag_id not in self._tracked_ids:
                self._tracked_tags.append(AprilTagTracker(new_tag, self.tracker_max_appearances, self.tracker_appearance_threshold))
                self._tracked_ids.append(new_tag.tag_id)

        self._prune_dead_trackers()

        self._active_tags = [tracker.detection for tracker in self._tracked_tags if tracker.active]

        self._shared_list.append(self._active_tags)

    def _prune_dead_trackers(self) -> None:
        """Drop trackers whose appearance count has fallen below 1.

        Rebuilds the tracked-tag and tracked-id lists together so they stay in
        sync (the previous in-place ``pop`` during iteration could skip entries).
        """
        survivors = []
        survivor_ids = []
        for tracker in self._tracked_tags:
            if tracker.appearances < 1:
                logger.info("Tag %s no longer tracked", tracker.detection.tag_id)
                continue
            survivors.append(tracker)
            survivor_ids.append(tracker.detection.tag_id)
        self._tracked_tags = survivors
        self._tracked_ids = survivor_ids

    def get_active_tags(self) -> List[AprilTagDetection]:
        return self._active_tags

    def get_tag_world_position(self, tag: AprilTagDetection) -> tuple:
        """
        Get the world position of a tag relative to the camera coordinate system.
        Returns (x, y, z) in meters.
        """
        if tag.pose_t is not None:
            return tuple(tag.pose_t.flatten())
        return None

    def transform_to_world_coordinate_system(self, tag: AprilTagDetection, 
                                           reference_tags: dict, 
                                           reference_positions: dict) -> tuple:
        """
        Transform tag position to a world coordinate system using reference tags.
        
        Args:
            tag: The target tag to get world position for
            reference_tags: Dict of {tag_id: AprilTagDetection} for reference tags
            reference_positions: Dict of {tag_id: (x, y, z)} known world positions
        
        Returns:
            (x, y, z) world coordinates in meters
        """
        if len(reference_tags) < 3:
            raise ValueError("Need at least 3 reference tags for coordinate transformation")
        
        # Get camera positions of reference tags
        camera_positions = []
        world_positions = []
        
        for tag_id, ref_tag in reference_tags.items():
            if ref_tag.pose_t is not None and tag_id in reference_positions:
                camera_positions.append(ref_tag.pose_t.flatten())
                world_positions.append(reference_positions[tag_id])
        
        if len(camera_positions) < 3:
            raise ValueError("Not enough reference tags with valid pose estimates")
        
        camera_positions = np.array(camera_positions)
        world_positions = np.array(world_positions)
        
        # Calculate transformation matrix using least squares
        # This assumes similarity transformation (rotation, translation, scale)
        
        
        # Initial guess
        initial_params = np.array([0, 0, 0, 0, 0, 0, 1])
        
        result = least_squares(self._transform_error, initial_params, 
                              args=(camera_positions, world_positions))
        
        if result.success:
            params = result.x
            translation = params[:3]
            rotation_vec = params[3:6]
            scale = params[6]
            
            # Transform target tag position
            if tag.pose_t is not None:
                rotation = Rotation.from_rotvec(rotation_vec)
                target_camera_pos = tag.pose_t.flatten()
                world_pos = scale * rotation.apply(target_camera_pos) + translation
                return tuple(world_pos)
        
        return None

    def _verify_affine_homography(self, tag):
        # Get homography
        homography = tag.homography

        # Get degrees of freedom that should be 0, 0, 1 (Affine transformation)
        dof1, dof2, dof3 = homography[2]

        # Verify if the homography is affine
        return abs(dof1) < AFFINE_THRESHOLD[0] and abs(dof2) < AFFINE_THRESHOLD[1] and abs(dof3) - 1 < AFFINE_THRESHOLD[2]

    def _verify_area(self, tag):

        # Get tag corners
        corners = tag.corners

        # Get tag width and height
        # Calculate the distance between the first and second corner
        width = np.linalg.norm(corners[0] - corners[1])
        # Calculate the distance between the second and third corner
        height = np.linalg.norm(corners[1] - corners[2])

        # Get tag area
        area = width * height

        # Verify if the tag area is in the range
        return area > self.area_detection_threshold

    #Filter detected tags to remove unwanted detections
    def _filter_tag(self, tag):
        # Add filters
        return (self._verify_affine_homography(tag) and
                self._verify_area(tag) and
                tag.tag_id <= self.max_tag_id)

    def _preprocess_image(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
        blured = cv2.GaussianBlur(gray, (5, 5), 0)  # Gaussian blur
        equalized = cv2.equalizeHist(blured)  # Histogram equalization

        return equalized

        # gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
        # # Add noise reduction
        # denoised = cv2.fastNlMeansDenoising(gray)
        
        # # Use bilateral filter instead of Gaussian for edge preservation
        # filtered = cv2.bilateralFilter(denoised, 9, 75, 75)
        
        # # Adaptive histogram equalization for better contrast
        # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        # equalized = clahe.apply(filtered)
        
        # return equalized

    def _transform_error(self, params, camera_pts, world_pts):
        # params: [tx, ty, tz, rx, ry, rz, scale]
        translation = params[:3]
        rotation_vec = params[3:6]
        scale = params[6]
        
        rotation = Rotation.from_rotvec(rotation_vec)
        transformed = scale * rotation.apply(camera_pts) + translation
        
        return (transformed - world_pts).flatten()

    def set_max_tag_id(self, max_tag_id: int):
        self.max_tag_id = max_tag_id
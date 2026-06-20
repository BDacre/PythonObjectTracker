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
    tag_id_whitelist (List[int]):
        Explicit list of tag IDs to accept. Only tags whose ID is in this list will be tracked.
        If None, all detected tag IDs are accepted. Use set_max_tag_id() to populate this from a range.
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
                 tag_size = 0.025, tag_id_whitelist: List[int] = None, estimate_tag_pose: bool = True, detector_params: dict = None,
                 tracker_max_appearances: int = 5, tracker_appearance_threshold: int = 3) -> None:
        """
        tag_size: physical side length of the tag in metres. Pass a float to use
        the same size for all families, or a dict mapping family name strings to
        sizes (e.g. {"tag36h11": 0.0266, "tag16h5": 0.02}) for per-family pose
        estimation when multiple families with different physical sizes are active.
        """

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

        def _make_detector(families: str) -> pat.Detector:
            return pat.Detector(
                families=families,
                nthreads=1,
                quad_decimate=detector_params["quad_decimate"],
                quad_sigma=detector_params["quad_sigma"],
                refine_edges=detector_params["refine_edges"],
                decode_sharpening=detector_params["decode_sharpening"],
                debug=detector_params["debug"],
            )

        # When multiple families with different sizes are provided, create one
        # detector per family.  A single combined detector lets tag16h5's 4×4
        # decoder consume quads that tag36h11's 6×6 decoder needs, causing the
        # larger-family tags to go undetected (cross-family quad interference).
        if isinstance(tag_size, dict):
            self._tag_sizes = {
                (k.encode() if isinstance(k, str) else k): v
                for k, v in tag_size.items()
            }
            self._tag_size = None
            self._per_family_detectors = {
                (k.encode() if isinstance(k, str) else k): _make_detector(
                    k if isinstance(k, str) else k.decode()
                )
                for k in tag_size.keys()
            }
            self._detector = None
        else:
            self._tag_sizes = None
            self._tag_size = tag_size
            self._per_family_detectors = None
            self._detector = _make_detector(tag_families)

        self._tracked_tags: List[AprilTagTracker] = []
        self._tracked_ids: List[int] = []
        self._active_tags: List[AprilTagDetection] = []
        self._last_raw_detections: List[AprilTagDetection] = []

        self.tracker_max_appearances = tracker_max_appearances
        self.tracker_appearance_threshold = tracker_appearance_threshold

        # NOTE: each detect() appends that frame's active detections to the shared
        self._shared_list = shared_list if shared_list is not None else list() #if not provided, create an empty local list

        # 3x3 camera matrix for per-family solvePnP pose estimation.
        fx, fy, cx, cy = self._camera_intrinsics
        self._camera_matrix_3x3 = np.array(
            [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64
        )

        self._estimate_tag_pose = estimate_tag_pose

        #Filtering options
        self.area_detection_threshold = DEFAULT_AREA_DETECTION_THRESHOLD
        self.tag_id_whitelist = set(tag_id_whitelist) if tag_id_whitelist is not None else None

    # def start(self) -> None:
    #     self._process.start()

    def detect(self) -> None:
        success, frame = self.cam.read_frame()
        if not success:
            logger.warning("Failed to read frame from camera.")
            return

        processed_image = self._preprocess_image(frame)

        if self._per_family_detectors is not None:
            # Run one detector per family to avoid cross-family quad interference
            # (e.g. tag16h5 consuming quads that tag36h11 needs).
            unfiltered_tags = []
            for fam_bytes, fam_det in self._per_family_detectors.items():
                raw = fam_det.detect(processed_image, estimate_tag_pose=False)
                for d in raw:
                    tag = AprilTagDetection().from_pupil_apriltags_detection(d)
                    if self._estimate_tag_pose:
                        size = self._tag_sizes.get(tag.tag_family)
                        if size is not None:
                            s = size / 2.0
                            obj_pts = np.array(
                                [[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0]],
                                dtype=np.float32,
                            )
                            ok, rvec, tvec = cv2.solvePnP(
                                obj_pts,
                                tag.corners.astype(np.float32),
                                self._camera_matrix_3x3,
                                np.zeros((4, 1)),
                            )
                            if ok:
                                tag.pose_R, _ = cv2.Rodrigues(rvec)
                                tag.pose_t = tvec
                    unfiltered_tags.append(tag)
        else:
            raw = self._detector.detect(
                processed_image,
                estimate_tag_pose=self._estimate_tag_pose,
                camera_params=self._camera_intrinsics,
                tag_size=self._tag_size,
            )
            unfiltered_tags = [AprilTagDetection().from_pupil_apriltags_detection(d) for d in raw]

        self._last_raw_detections = unfiltered_tags

        #determine what detected tags to keep
        new_tags = list(filter(self._filter_tag, unfiltered_tags))
        logger.debug(
            "detect: raw=%s  filtered_in=%s  rejected=%s",
            [(d.tag_family, d.tag_id) for d in unfiltered_tags],
            [(d.tag_family, d.tag_id) for d in new_tags],
            [(d.tag_family, d.tag_id, "affine" if not self._verify_affine_homography(d) else "area" if not self._verify_area(d) else "whitelist")
             for d in unfiltered_tags if d not in new_tags],
        )

        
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
            tag_key = (new_tag.tag_id, new_tag.tag_family)
            if tag_key not in self._tracked_ids:
                self._tracked_tags.append(AprilTagTracker(new_tag, self.tracker_max_appearances, self.tracker_appearance_threshold))
                self._tracked_ids.append(tag_key)

        self._prune_dead_trackers()

        self._active_tags = [tracker.detection for tracker in self._tracked_tags if tracker.active]

        self._shared_list.append(self._active_tags)

    def _prune_dead_trackers(self) -> None:
        """Drop trackers whose appearance count has fallen below 1.

        Rebuilds the tracked-tag and tracked-id lists together so they stay in
        sync (the previous in-place ``pop`` during iteration could skip entries).
        """
        survivors = []
        for tracker in self._tracked_tags:
            if tracker.appearances < 1:
                logger.info("Tag %s no longer tracked", tracker.detection.tag_id)
                continue
            survivors.append(tracker)
        self._tracked_tags = survivors
        self._tracked_ids = [(t.detection.tag_id, t.detection.tag_family) for t in survivors]

    def get_raw_detections(self) -> List[AprilTagDetection]:
        """Return all raw detections from the most recent detect() call, before any filtering."""
        return self._last_raw_detections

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
        whitelist_pass = self.tag_id_whitelist is None or tag.tag_id in self.tag_id_whitelist
        return (self._verify_affine_homography(tag) and
                self._verify_area(tag) and
                whitelist_pass)

    def _preprocess_image(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _transform_error(self, params, camera_pts, world_pts):
        # params: [tx, ty, tz, rx, ry, rz, scale]
        translation = params[:3]
        rotation_vec = params[3:6]
        scale = params[6]
        
        rotation = Rotation.from_rotvec(rotation_vec)
        transformed = scale * rotation.apply(camera_pts) + translation
        
        return (transformed - world_pts).flatten()

    def set_max_tag_id(self, max_tag_id: int) -> None:
        self.tag_id_whitelist = set(range(max_tag_id + 1))
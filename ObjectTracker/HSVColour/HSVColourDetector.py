import os.path
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ObjectTracker.CameraControl import CameraControl
# from .Homeography import calculate_homography, pixel_to_real_world  # Not used
from ObjectTracker.Detector import Detector
from ObjectTracker.Detection import Detection
from ObjectTracker.Tracker import Tracker
from .ColourDetection import HSVColourDetection
from .HSVColourTracker import HSVColourTracker
import uuid
import numpy as np
import cv2

"""
HSVColourDetector is a class for detecting and tracking colored objects in video frames using HSV color space.
It provides functionality to filter objects by color, track them frame-to-frame, and manage detected objects.

Attributes:
    cam (CameraControl): The camera control object used to read frames and get camera parameters.
    _cam_principal_point (tuple): The camera's principal point coordinates (cx, cy).
    _cam_focal_length (tuple): The camera's focal lengths (fx, fy).
    _camera_intrinsics (list): Camera intrinsic parameters [fx, fy, cx, cy].
    _colour (str): The color to detect (e.g., "BLUE", "RED", "GREEN").
    _colour_dict (dict): Dictionary mapping color names to HSV threshold ranges.
    _area_detected_object (int): Minimum area threshold for detected objects.
    _region_mask (np.ndarray): Optional region mask to limit detection area.
    _shared_list (list): Shared list for inter-process communication.
    _tracked_objects (list[HSVColourTracker]): List of currently tracked objects.
    _tracked_ids (list[int]): List of IDs of currently tracked objects.
    _active_objects (list[HSVColourTracker]): List of active objects being tracked.
    _show_masked_image (bool): Whether to display the masked image for debugging.
    _frame_to_frame_tracking_method (str): Tracking method ("iou" or "radius").
    _iou_threshold (float): IoU threshold for object matching.
    _radius_threshold (int): Distance threshold for radius-based tracking.

Methods:
    __init__(cam, colour_to_detect, colour_dict, shared_list, area_detected_object, region_mask):
        Initializes the HSVColourDetector with camera, color settings, and tracking parameters.
    detect() -> None:
        Processes the current frame to detect and track colored objects.
    get_active_objects() -> list[ColourDetection]:
        Returns the list of currently active tracked objects.
    set_colour(colour_to_detect):
        Sets the color to detect from the predefined color dictionary.
        
    show_masked_image(show_masked_image):
        Enables or disables display of the masked image for debugging.
    tracking_method_iou(iou_threshold):
        Sets the tracking method to IoU-based with specified threshold.
    tracking_method_radius(radius_threshold):
        Sets the tracking method to radius-based with specified threshold.
    _detect_coloured_object(frame, hsv_threshold, area_threshold, region_mask):
        Detects colored objects in a frame using HSV thresholding.
    _mask_frame(frame, hsv_threshold, region_mask):
        Creates a binary mask for the specified color in HSV space.
    _get_hsv_threshold(colour_to_detect):
        Retrieves HSV threshold ranges for the specified color.
    _assign_ids(detections, previous_detections, iou_threshold):
        Assigns consistent IDs to detections across frames using tracking.
    _convert_bbox_format(bbox):
        Converts bounding box format from (x, y, w, h) to (left, top, right, bottom).
    _bounding_box_iou(bbox_a, bbox_b):
        Calculates Intersection over Union (IoU) between two bounding boxes.

Parameters:
    cam (CameraControl): 
        The camera control object for reading frames and accessing camera parameters.
    colour_to_detect (str, optional): 
        The color to detect. Must be a key in colour_dict. If None, no specific color is set.
    colour_dict (dict, optional): 
        Dictionary mapping color names to HSV threshold ranges. Uses default colors if None.
        Format: {"COLOR_NAME": [[(h_min, s_min, v_min), (h_max, s_max, v_max)], ...]}
    shared_list (list, optional): 
        A shared list for inter-process communication to store active objects. Creates local list if None.
    area_detected_object (int, optional): 
        Minimum area threshold for object detection in pixels. Default is 600.
    region_mask (np.ndarray, optional): 
        Binary mask to limit detection to specific regions. If None, entire frame is used.
"""
class HSVColourDetector(Detector):
    def __init__(self, cam:CameraControl, colour_to_detect:str=None, colour_dict:dict=None, shared_list:list[Detection]=None, 
                 area_detected_object: int = 600, region_mask:np.ndarray=None, tracker_max_appearances: int = 5, tracker_appearance_threshold: int = 3):


        self.cam: CameraControl = cam
        self._cam_principal_point = cam.get_principal_point()
        self._cam_focal_length = cam.get_focal_length()
        self._camera_intrinsics = [self._cam_focal_length[0], self._cam_focal_length[1], self._cam_principal_point[0], self._cam_principal_point[1]]
        
        self._colour = colour_to_detect
        self._colour_dict = colour_dict if colour_dict is not None else {
            # Threshold for detecting certain colours in HSV space
            "BLUE": [[(97, 150, 90), (120, 255, 255)]], #"BLUE": [[(105, 75, 30), (130, 255, 255)]],
            "RED": [[(0, 50, 50), (15, 175, 255)], [(165, 50, 50), (180, 175, 255)]],
            "GREEN": [[(36, 25, 25), (70, 255, 255)]],
            "ORANGE": [[(5, 50, 50), (15, 255, 255)]]
        }
        self._area_detected_object = area_detected_object
        self._region_mask = region_mask

        self._shared_list = shared_list if shared_list is not None else list() #if not provided, create an empty local list

        self._tracked_objects: list[HSVColourDetection] = []
        self._tracked_ids: list[int] = []
        self._active_objects: list[HSVColourDetection] = []

        self.tracker_max_appearances = tracker_max_appearances
        self.tracker_appearance_threshold = tracker_appearance_threshold

        self._estimate_object_position = False
        self._homography_matrix = None
        
        self._show_masked_image = False

        self._frame_to_frame_tracking_method = "iou"
        self._iou_threshold = 0.1
        self._radius_threshold = 50


    def detect(self) -> None:
        # now = time.perf_counter()
        success, frame = self.cam.read_frame()
        if not success:
            print("Failed to read frame from camera.")
            return

        #processed_image = self._preprocess_image(frame)
        if self._colour is None:
            print("No colour set. Please set a colour to detect before detecting.")
            return
        
        hsv_threshold = self._get_hsv_threshold(self._colour)
        if hsv_threshold is None:
            print(f"Colour {self._colour} not found in colour dict")
            return

        detections = self._detect_coloured_object(frame, hsv_threshold, self._area_detected_object, 
                                                  region_mask=self._region_mask)
        
        if self._estimate_object_position:
            detections = self._estimate_object_position(detections, self._object_height)

        # Assign IDs based on previously active objects
        detections = self._assign_ids(detections, self._tracked_objects, self._iou_threshold)

        if self._estimate_object_position:
            detections = self._estimate_object_position(detections, self._object_height)

        #Check Objects that were previously tracked and update them if they are still present
        for tracked_object in self._tracked_objects:
            found = False
            for current_detection in detections:
                if tracked_object.compare(current_detection): #check if the object has the same ID
                    tracked_object.update(True, current_detection) #update the object
                    found = True
                    break

            if not found:
                tracked_object.update(False)

        # Add new tracked objects to the list
        for detection in detections:
            if detection.id not in self._tracked_ids:
                self._tracked_objects.append(HSVColourTracker(detection, self.tracker_max_appearances, self.tracker_appearance_threshold))
                self._tracked_ids.append(detection.id)

        #Remove objects that are no longer tracked
        for index, tracked_object in enumerate(self._tracked_objects):
            if tracked_object.appearances < 1:
                self._tracked_objects.pop(index)
                self._tracked_ids.remove(tracked_object.detection.id)
                print(f"OBJECT {tracked_object.detection.id} NO LONGER TRACKED")

        # for tracked_tag in self.tracked_tags:
        #     if tracked_tag.active:
        #         print(time.perf_counter(), tracked_tag.detection.tag_id, tracked_tag.appearances)
        self._active_objects = list(filter(lambda object: object.active, self._tracked_objects))
        self._active_objects = list(map(lambda object: object.detection, self._active_objects))

        self._shared_list.append(self._active_objects) 
    

    def _detect_coloured_object(self, frame, hsv_threshold:list[tuple[int, int, int]], 
                                area_detected_object:int, region_mask:np.ndarray=None):

        masked_frame = self._mask_frame(frame, hsv_threshold, region_mask)

        # Find contours of the coloured object in the masked region
        contours, _ = cv2.findContours(masked_frame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        return_detections = []

        for i, c in enumerate(contours):

            area = cv2.contourArea(c)
            # If area is less than threshold, dont bother computing detection
            if area < area_detected_object:
                continue

            detection = HSVColourDetection()
            detection.colour = self._colour
            detection.area = area

            #Bounding Box
            detection.contour = cv2.approxPolyDP(c, 3, True)
            detection.bounding_box = cv2.boundingRect(detection.contour)
            # print(f"Bounding Box: {detection.bounding_box}")


            M = cv2.moments(c)
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            detection.center = [cx, cy]
            detection.centre = [cx, cy]  # For compatibility

            return_detections.append(detection)

        #print(f"calculateObjectCenterFromImage - Object Center: {coordinates[0][0], coordinates[0][1]}")
        return return_detections
    

    def _mask_frame(self, frame: np.ndarray, hsv_threshold:list[tuple[int, int, int]], 
                   region_mask:np.ndarray=None) -> np.ndarray:
        
        MORPH_ITERATIONS = 10
        
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, hsv_threshold[0][0], hsv_threshold[0][1])
        #if multiple thresholds, combine them
        if (len(hsv_threshold) > 1):
            mask_2 = cv2.inRange(hsv, hsv_threshold[1][0], hsv_threshold[1][1])
            mask = cv2.bitwise_or(mask, mask_2)

        imask = mask > 0
        masked_image = np.zeros_like(frame, np.uint8)
        masked_image[imask] = frame[imask]

        if region_mask is not None:
            masked = cv2.bitwise_and(mask, mask, mask=region_mask)
        else:
            masked = mask

        # # Improve mask by using morphological operations to remove noise
        # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        # mask_cleaned = cv2.morphologyEx(imask, cv2.MORPH_OPEN, kernel)

        edges = cv2.Canny(frame, 100, 200, apertureSize=3)
        # cv2.imshow('DEBUG CANNY', edges)
        edge_inv = 255 - edges

        # Use dialtion and erosion to increase the size of the border
        kernel = np.ones((3, 3), 'uint8')
        #erode = cv2.erode(edge_inv, kernel, iterations=1)
        clean = cv2.morphologyEx(edge_inv, cv2.MORPH_CLOSE, kernel, iterations= MORPH_ITERATIONS) #MORPH close is Dilation followed by Erosion

        # Combine the two images
        final = cv2.bitwise_and(clean, masked)
        if self._show_masked_image:
            i_final_mask = final > 0
            cleaned_masked_image = np.zeros_like(frame, np.uint8)
            cleaned_masked_image[i_final_mask] = frame[i_final_mask]

            cv2.imshow('DEBUG CLEANED MASKED IMAGE', cleaned_masked_image)

        return final


    def get_active_objects(self) -> list[HSVColourDetection]:
        return self._active_objects


    def set_colour(self, colour_to_detect:str):
        self._colour = colour_to_detect


    def _get_hsv_threshold(self, colour_to_detect:str):
        colour_to_detect = colour_to_detect.upper()
        if colour_to_detect not in self._colour_dict:
            print(f"Colour {colour_to_detect} not found in colour dict")
            return None
        return self._colour_dict[colour_to_detect]


    def _assign_ids(self, detections: list[HSVColourDetection], previous_detections: list[HSVColourDetection], iou_threshold: float = 0.3):
        """
        Assign IDs to detections based on bounding box overlap with previous detections.
        
        Args:
            detections: Current frame detections
            previous_detections: Previous frame detections (from _active_objects)
            iou_threshold: Minimum IoU to consider detections as the same object
        
        Returns:
            List of detections with assigned IDs
        """
        # If no previous detections, assign new IDs to all
        if not previous_detections:
            for detection in detections:
                detection.id = str(uuid.uuid4())
            return detections
        
        if(len(detections) == 0):
            return detections
        
        # Track which previous detections have been matched
        matched_previous = set()
        if self._frame_to_frame_tracking_method == "iou":
            # For each current detection, find best match from previous frame
            for detection in detections:
                best_iou = 0
                best_match_id = None
                best_match_index = None
                
                current_bbox = self._convert_bbox_format(detection.bounding_box)
                
                for i, prev_detection in enumerate(previous_detections):
                    if i in matched_previous:
                        continue
                        
                    prev_bbox = self._convert_bbox_format(prev_detection.detection.bounding_box)
                    iou = self._bounding_box_iou(current_bbox, prev_bbox)
                    
                    if iou > best_iou and iou >= iou_threshold:
                        best_iou = iou
                        best_match_id = prev_detection.detection.id
                        best_match_index = i
                
                # Assign ID based on match result
                if best_match_id is not None:
                    detection.id = best_match_id
                    matched_previous.add(best_match_index)
                else:
                    # No good match found, assign new ID
                    detection.id = str(uuid.uuid4())

        elif self._frame_to_frame_tracking_method == "radius":
            # For each current detection, find best match from previous frame
            for detection in detections:
                best_distance = float('inf')
                best_match_id = None
                best_match_index = None

                for i, prev_detection in enumerate(previous_detections):
                    if i in matched_previous:
                        continue
                        
                    current_distance = np.linalg.norm(np.array(detection.centre) - np.array(prev_detection.detection.centre))
                    if current_distance < best_distance and current_distance < self._radius_threshold:
                        best_distance = current_distance
                        best_match_id = prev_detection.detection.id
                        best_match_index = i
                
                # Assign ID based on match result
                if best_match_id is not None:
                    detection.id = best_match_id
                    matched_previous.add(best_match_index)
                else:
                    # No good match found, assign new ID
                    detection.id = str(uuid.uuid4())

        else:
            raise ValueError(f"Invalid frame to frame tracking method: {self._frame_to_frame_tracking_method}")
        
        return detections


    def _convert_bbox_format(self, bbox):
        x, y, w, h = bbox
        return (x, y, x + w, y + h)
    

    def _bounding_box_iou(self, bbox_a: tuple[int, int, int, int], bbox_b: tuple[int, int, int, int]):
        '''
        Helper function to calculate the ratio between intersection and the union of
        two bounding boxes bbox_a and bbox_b
        bbox_a[0], bbox_a[1], bbox_a[2], bbox_a[3] <-> left, top, right, bottom
        '''
        
        intersection_width = np.maximum(0, (np.minimum(bbox_a[2], bbox_b[2]) - np.maximum(bbox_a[0], bbox_b[0])))
        intersection_height = np.maximum(0, (np.minimum(bbox_a[3], bbox_b[3]) - np.maximum(bbox_a[1], bbox_b[1])))
        intersection_area = intersection_width * intersection_height
        
        area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
        area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
        union_area = area_a + area_b - intersection_area
    
        return float(intersection_area) / union_area
    

    def show_masked_image(self, show_masked_image:bool = True):
        self._show_masked_image = show_masked_image


    def tracking_method_iou(self, iou_threshold:float = 0.1):
        self._frame_to_frame_tracking_method = "iou"
        self._iou_threshold = iou_threshold


    def tracking_method_radius(self, radius_threshold:int = 50):
        self._frame_to_frame_tracking_method = "radius"
        self._radius_threshold = radius_threshold

    def estimate_object_position(self, estimate_object_position:bool = True):
        if(self._homography_matrix is None):
            raise ValueError("Homography matrix is not set. Please set the homography matrix first.")
        self._estimate_object_position = estimate_object_position

    def get_largest_object(self) -> HSVColourDetection:
        if len(self._active_objects) == 0:
            return None
        return max(self._active_objects, key=lambda x: x.area)
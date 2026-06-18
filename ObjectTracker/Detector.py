from abc import ABC, abstractmethod
import numpy as np
import cv2

class Detector(ABC):
    # Attributes set by concrete subclasses in their own __init__:
    #   cam: CameraControl
    #   _cam_principal_point: tuple[float, float]
    #   _cam_focal_length: tuple[float, float]
    #   _camera_intrinsics: list[float]

    @abstractmethod
    def detect(self):
        raise NotImplementedError
    
    def get_camera_intrinsics(self):
        return self._camera_intrinsics
    
    def get_principal_point(self):
        return self._cam_principal_point
    
    def get_focal_length(self):
        return self._cam_focal_length

    def close(self):
        self.cam.close_camera()
    
    def calculate_homography(self, points_initial_ref_frame, known_points_transformed_ref_frame):
        """
        Calculate the homography matrix between two sets of points.

        Args:
            points_initial_ref_frame: The pixel coordinates of the known points.
            known_points_transformed_ref_frame: The coordinates of the known points.
        """
        homography_matrix, _ = cv2.findHomography(np.array(points_initial_ref_frame, dtype=np.float32), np.array(known_points_transformed_ref_frame, dtype=np.float32))
        return homography_matrix
    
    def homography_transform(self, homography_matrix, point):
        """
        Transform a point using the homography matrix.

        Args:
            homography_matrix: The homography matrix to use.
            point: The point to transform.
        """
        
        point_homogeneous = np.array([point[0], point[1], 1], dtype=np.float32)
        trandformed_point = np.dot(homography_matrix, point_homogeneous)
        trandformed_point /= trandformed_point[2]  # Normalize by the third element
        return trandformed_point[:2]
    
    def pixel_to_3d_world(self, point_2d, z_world, camera_matrix =None):
        """
        Convert 2D pixel coordinates to 3D world coordinates with known Z
        
        Args:
            camera_matrix: 3x3 camera intrinsic matrix
            point_2d: (x_pixel, y_pixel) coordinates
            z_world: Known world Z coordinate
        """

        if camera_matrix is None:
            # self._camera_intrinsics is the flat [fx, fy, cx, cy] form.
            fx, fy, cx, cy = self._camera_intrinsics
        else:
            # camera_matrix is a 3x3 intrinsic matrix.
            fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
            cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
        
        # Convert to normalized camera coordinates
        x_normalized = (point_2d[0] - cx) / fx
        y_normalized = (point_2d[1] - cy) / fy
        
        # Scale by known Z to get world coordinates
        x_world = x_normalized * z_world
        y_world = y_normalized * z_world
        
        return (x_world, y_world, z_world)
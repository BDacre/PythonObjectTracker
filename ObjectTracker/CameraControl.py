import cv2
import numpy as np
from Calibration.calibrate import *

class CameraControl:
    def __init__(self, camera_index:int, calibration_dir:str):
        
        self._camera_index = camera_index
        self.camera = cv2.VideoCapture(camera_index)
        
        self.frame = None
        self._img_width = int(self.camera.get(3))
        self._img_height = int(self.camera.get(4))
        self._calibration_dir = calibration_dir
        self._exposure = 1/32
        self._camera_matrix = None
        self._distortion_matrix = None


    def calibrate_camera(self, calibration_dir:str|None):
        if calibration_dir is None:
            calibration_dir = self._calibration_dir
        self._camera_matrix, self._distortion_matrix = loadCoefficients(calibration_dir)
        return self._camera_matrix, self._distortion_matrix

    def set_camera_exposure_properties(self, exposure:int):

        self._exposure = exposure

        successful = True
        if not self.camera.isOpened():
            raise Exception("ERROR - Cannot open camera")

        self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
        if not (self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)):
            print("Warning - Auto Exposure not disabled")
            successful = False

        if not (self.camera.set(cv2.CAP_PROP_EXPOSURE, np.log2(self._exposure))):
            print("Warning - Exposure not set")
            successful = False

        return successful


    def read_frame(self, undistort:bool=True)-> tuple[bool, any]:
        ret, frame = self.camera.read()

        if ret:
            if undistort:
                frame = undestortImage(frame, self._camera_matrix, self._distortion_matrix)
        else:
            frame = None

        self.frame = frame

        return ret, self.frame

    def close_camera(self):
        self.camera.release()
        cv2.destroyAllWindows()

    def get_camera_intrinsics(self):
        return self._camera_matrix, self._distortion_matrix

    def get_principal_point(self):
        if self._camera_matrix is not None:
            return self._camera_matrix[0, 2], self._camera_matrix[1, 2]
        return None
    
    def get_focal_length(self):
        if self._camera_matrix is not None:
            return self._camera_matrix[0, 0], self._camera_matrix[1, 1]
        return None

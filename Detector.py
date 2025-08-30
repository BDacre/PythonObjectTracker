from abc import ABC, abstractmethod


class Detector(ABC):
    def __init__(self) -> None:
        self.cam
        self._cam_principal_point
        self._cam_focal_length
        self._camera_intrinsics
        self.appearances
        self.threshold

    @abstractmethod
    def detect(self):
        raise NotImplementedError
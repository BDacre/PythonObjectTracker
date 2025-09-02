import time

class Detection:
    def __init__(self):

        self.detection_type = None
        """The type of the detection."""
        
        self.detection_timestamp = time.time()
        """The timestamp of the detection."""

        self.center = None
        """The center of the detection in image pixel coordinates."""

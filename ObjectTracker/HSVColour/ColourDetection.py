from ObjectTracker.Detection import Detection

class HSVColourDetection(Detection):

    """Detection object for HSV colour detection
    """

    def __init__(self):
        self.detection_type = "HSVCOLOUR"
        self.colour: str = None
        "The colour of the object."
        self.center = None
        "The center of the detection in image pixel coordinates."
        self.area = None
        "The area of the detection in image pixel coordinates."
        self.bounding_box = None
        "The bounding box of the detection in image pixel coordinates."
        self.contour = None
        "The contour of the detection in image pixel coordinates."

    @property
    def centre(self):
        """British-spelling alias for :attr:`center`; kept in sync both ways."""
        return self.center

    @centre.setter
    def centre(self, value):
        self.center = value

    def __str__(self):
        return (
            "Detection object:"
            + "\ncolour = "
            + str(self.colour)
            + "\ncentre = "
            + str(self.centre)
            + "\narea = "
            + str(self.area)
            + "\nbounding_box = "
            + str(self.bounding_box)
            + "\ncontour = "
            + str(self.contour)
            + "\n"
        )

    def __repr__(self):
        return self.__str__()

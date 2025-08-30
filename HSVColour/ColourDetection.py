class ColourDetection:

    """Detection object for HSV colour detection
    """

    def __init__(self):
        self.colour: str = None
        "The colour of the object."
        self.center = None
        "The center of the detection in image pixel coordinates."
        self.centre = None  # Alias for compatibility
        "The centre of the detection in image pixel coordinates."
        self.area = None
        "The area of the detection in image pixel coordinates."
        self.bounding_box = None
        "The bounding box of the detection in image pixel coordinates."
        self.contour = None
        "The contour of the detection in image pixel coordinates."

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
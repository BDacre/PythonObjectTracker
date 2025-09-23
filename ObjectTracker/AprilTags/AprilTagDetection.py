from ObjectTracker.Detection import Detection
import pupil_apriltags

class AprilTagDetection(Detection):
    def __init__(self):
        super().__init__()

        self.detection_type = "APRILTAG"
        
        self.tag_family: str = None
        """The April tagfamily of the tag."""


        self.tag_id: int = None
        """The decoded ID of the tag."""

        
        self.hamming: int = None
        """How many error bits were corrected?
        Note: accepting large numbers of corrected errors leads to greatly increased
        false positive rates.
        Note: As of this implementation, the detector cannot detect tags with a Hamming
        distance greater than 2.
        """

    
        self.decision_margin = None
        """A measure of the quality of the binary decoding process
        The average difference between the intensity of a data bit versus the decision
        threshold. Higher numbers roughly indicate better decodes. This is a reasonable
        measure of detection accuracy only for very small tags--not effective for larger
        tags (where we could have sampled anywhere within a bit cell and still gotten a
        good detection.)
        """
        
        self.homography = None
        """
        The 3x3 homography matrix describing the projection from an "ideal" tag (with
        corners at (-1,1), (1,1), (1,-1), and (-1, -1)) to pixels in the image.
        """

        self.corners = None
        """The corners of the tag in image pixel coordinates. These always wrap counter-
        clock wise around the tag."""


        self.pose_R = None
        """ Rotation matrix of the pose estimate."""
        self.pose_t = None
        """ Translation of the pose estimate."""
        self.pose_err = None
        """ Object-space error of the estimation."""

        self.pose_R = None
        """ Rotation matrix of the pose estimate."""
        self.pose_t = None
        """ Translation of the pose estimate."""
        self.pose_err = None
        """ Object-space error of the estimation."""

    def __str__(self):
        return (
            "Detection object:"
            + "\ntag_family = "
            + str(self.tag_family)
            + "\ntag_id = "
            + str(self.tag_id)
            + "\nhamming = "
            + str(self.hamming)
            + "\ndecision_margin = "
            + str(self.decision_margin)
            + "\nhomography = "
            + str(self.homography)
            + "\ncenter = "
            + str(self.center)
            + "\ncorners = "
            + str(self.corners)
            + "\npose_R = "
            + str(self.pose_R)
            + "\npose_t = "
            + str(self.pose_t)
            + "\npose_err = "
            + str(self.pose_err)
            + "\n"
        )
    def from_pupil_apriltags_detection(self, detection: pupil_apriltags.Detection):
        self.tag_family = detection.tag_family
        self.tag_id = detection.tag_id
        self.hamming = detection.hamming
        self.decision_margin = detection.decision_margin
        self.homography = detection.homography
        self.center = detection.center
        self.corners = detection.corners
        
        #Add the pose information from the pupil_apriltags detection if it exists
        if hasattr(detection, 'pose_R') and detection.pose_R is not None:
            self.pose_R = detection.pose_R
            self.pose_t = detection.pose_t
            self.pose_err = detection.pose_err
        
        return self
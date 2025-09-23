"""
ObjectTracker - A comprehensive package for object detection and tracking.

This package provides tools for detecting and tracking objects using various methods
including AprilTags and HSV color detection.
"""

# Core modules
from .Tracker import Tracker
from .CameraControl import CameraControl
from .Detector import Detector
from .Detection import Detection

# Visualization utilities
from .Visualization import (
    plotPoint, plotText, plotBoundingBox,
    CENTER_COLOR, CORNER_COLOR, BOUNDING_BOX_COLOR
)

# AprilTags subpackage
from .AprilTags import (
    AprilTagDetector,
    AprilTagTracker, 
    AprilTagDetection
)

# HSV Color detection subpackage
from .HSVColour import (
    HSVColourDetector,
    HSVColourTracker,
    HSVColourDetection
)

from .Regions import (
    Region
)

# Version info
__version__ = "0.1.0"
__author__ = "Bailey Dacre"

# Public API
__all__ = [
    # Core classes
    "Tracker",
    "CameraControl", 
    "Detector",
    "Detection",
    
    # Visualization functions
    "plotPoint",
    "plotText", 
    "plotBoundingBox",
    "CENTER_COLOR",
    "CORNER_COLOR", 
    "BOUNDING_BOX_COLOR",
    
    # AprilTags
    "AprilTagDetector",
    "AprilTagTracker",
    "AprilTagDetection",
    
    # HSV Color detection
    "HSVColourDetector", 
    "HSVColourTracker",
    "HSVColourDetection",
    
    # Regions
    "Region",
]

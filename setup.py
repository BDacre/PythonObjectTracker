from setuptools import setup, find_packages

setup(
    name="ObjectTracker",  # Changed to match directory name
    version="0.1.0",
    packages=find_packages(include=['AprilTags', 'AprilTags.*', 'HSVColour', 'HSVColour.*', 'HelperMethods', 'HelperMethods.*', 'Calibration', 'Calibration.*']),
    py_modules=['Tracker', 'CameraControl', 'Detector', 'Visualization', 'Detection'],
    install_requires=[
        'opencv-python>=4.5.0',
        'pupil-apriltags>=1.0.0',
        'numpy>=1.19.0',
    ],
    author="Bailey Dacre",
    description="A package for Object detection and tracking",
    python_requires=">=3.6",
)

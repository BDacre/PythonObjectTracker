import numpy as np
class TagPose:
    def __init__(self, position:np.ndarray, rotation:np.ndarray, description:str=None):
        self.position = position
        self.rotation = rotation
        self.description = description if description is not None else None
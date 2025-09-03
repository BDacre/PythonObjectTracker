
from turtle import color
import cv2

LINE_LENGTH = 5
CENTER_COLOR = (0, 255, 0)
CORNER_COLOR = (255, 0, 255)
BOUNDING_BOX_COLOR = (0, 0, 255)  # Red color for bounding boxes


#plot points
def plotPoint(image, center, colour):

    center = (int(center[0]), int(center[1]))

    image = cv2.line(image, (center[0] - LINE_LENGTH, center[1]), (center[0] + LINE_LENGTH, center[1]), colour, 3)

    image = cv2.line(image, (center[0], center[1] - LINE_LENGTH), (center[0], center[1] + LINE_LENGTH), colour, 3)

    return image



# plot text
def plotText(image, center, colour, text):

    center = (int(center[0]) + 4, int(center[1]) - 4)

    return cv2.putText(image, str(text), center, cv2.FONT_HERSHEY_SIMPLEX, 1, colour, 3)


# plot bounding box
def plotBoundingBox(image, bounding_box, colour, thickness=2):
    """
    Draw a bounding box on the image.
    
    Args:
        image: The image to draw on
        bounding_box: Tuple (x, y, w, h) from cv2.boundingRect
        colour: Color tuple (B, G, R)
        thickness: Line thickness
    
    Returns:
        Modified image with bounding box drawn
    """
    x, y, w, h = bounding_box
    top_left = (int(x), int(y))
    bottom_right = (int(x + w), int(y + h))
    
    return cv2.rectangle(image, top_left, bottom_right, colour, thickness)

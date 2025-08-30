import numpy as np
import cv2

# def findPositionInGlobal(point:tuple[int,int], region_points_pixels, region_coordinates):
#
#     box_width, box_length  = boxDim(region_coordinates)
#
#     pix_x_range1 = region_points_pixels[1][0] - region_points_pixels[0][0]
#     pix_x_range2 = region_points_pixels[3][0] - region_points_pixels[2][0]
#
#     pix_y_range1 = region_points_pixels[2][1] - region_points_pixels[0][1]
#     pix_y_range2 = region_points_pixels[3][1] - region_points_pixels[1][1]
#
#     x = box_width * ((point[0] - region_points_pixels[0][0] / pix_x_range1) + (point[0] - region_points_pixels[2][0] / pix_x_range2)) / 2
#     y = box_length * ((point[1] - region_points_pixels[0][1] / pix_y_range1) + (
#                 point[1] - region_points_pixels[1][1] / pix_y_range2)) / 2
#
#     return x,y
#
#
# def boxDim(points):
#     x_coordinates, y_coordinates = zip(*points)
#     width = min(x_coordinates) - max(x_coordinates)
#     length = min(y_coordinates) - max(y_coordinates)
#     return width, length

# Calculate homography to map pixel coordinates to real-world coordinates
def calculate_homography(marker_centre_points, marker_coordinates):
    homography_matrix, _ = cv2.findHomography(np.array(marker_centre_points, dtype=np.float32), np.array(marker_coordinates, dtype=np.float32))
    return homography_matrix


# Apply homography to transform pixel coordinates to real-world coordinates
def pixel_to_real_world(homography_matrix, point):
    point_homogeneous = np.array([point[0], point[1], 1], dtype=np.float32)
    real_world_point = np.dot(homography_matrix, point_homogeneous)
    real_world_point /= real_world_point[2]  # Normalize by the third element
    return real_world_point[:2]
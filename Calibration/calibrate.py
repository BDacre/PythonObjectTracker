import os.path
import numpy as np
import cv2
import glob
from HelperMethods.userInput import *

# termination criteria
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def calibrate(dir_path:str, image_prefix:str, image_format:str, square_size:float, num_points_width:int=5, num_points_height=4, show_images:bool=False):
    """ Apply camera calibration operation for images in the given directory path. """
    # prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(8,6,0)
    objp = np.zeros((num_points_height * num_points_width, 3), np.float32)
    objp[:, :2] = np.mgrid[0:num_points_width, 0:num_points_height].T.reshape(-1, 2)

    objp = objp * square_size

    # Arrays to store object points and image points from all the images.
    objpoints = []  # 3d point in real world space
    imgpoints = []  # 2d points in image plane.

    if dir_path[-1:] == '/':
        dir_path = dir_path[:-1]

    images = glob.glob(dir_path + '/' + image_prefix + '*.' + image_format)

    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Find the chess board corners
        ret, corners = cv2.findChessboardCorners(gray, (num_points_width, num_points_height), None)

        # If found, add object points, image points (after refining them)
        if ret:
            objpoints.append(objp)

            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(corners2)

            if(show_images):
                # Draw and display the corners
                img = cv2.drawChessboardCorners(img, (num_points_width, num_points_height), corners2, ret)
                cv2.imshow("Chess board", img)
                cv2.waitKey(0)

    ret, camera_matrix, distortion_matrix, rot_vecs, trans_vecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

    return [ret, camera_matrix, distortion_matrix, rot_vecs, trans_vecs]


def saveCoefficients(camera_matrix, distortion_matrix, path, camera_matrix_file_name:str="camera_matrix.txt", distortion_matrix_file_name:str="distortion_matrix.txt"):

    CAMERA_MATRIX_FILE = os.path.join(path,  camera_matrix_file_name)
    DISTORTION_MATRIX_FILE = os.path.join(path, distortion_matrix_file_name)

    if(os.path.exists(CAMERA_MATRIX_FILE)):
        print("Camera Matrix File Exists. Press 'Y' to overwrite or 'N' to exit")
        if(userInputYesNo()):
            os.remove(CAMERA_MATRIX_FILE)
        else:
            exit()

    if(os.path.exists(DISTORTION_MATRIX_FILE)):
        print("Distortion Matrix File Exists. Press 'Y' to overwrite or 'N' to exit")
        if(userInputYesNo()):
            os.remove(DISTORTION_MATRIX_FILE)
        else:
            exit()

    mtx = np.matrix(camera_matrix)
    with open(CAMERA_MATRIX_FILE, 'wb') as f:
        for line in mtx:
            np.savetxt(f, line, fmt='%.5f')

    dist = np.matrix(distortion_matrix)
    with open(DISTORTION_MATRIX_FILE, 'wb') as f:
        for line in dist:
            np.savetxt(f, line, fmt='%.5f')


def loadCoefficients(calibration_coefficients_path:str, camera_matrix_file_name:str= "camera_matrix.txt", distortion_matrix_file_name:str="distortion_matrix.txt"):

    camera_matrix_file = os.path.join(calibration_coefficients_path, camera_matrix_file_name)
    distortion_matrix_file = os.path.join(calibration_coefficients_path, distortion_matrix_file_name)

    camera_matrix = np.loadtxt(camera_matrix_file, dtype=float)
    dist_matrix = np.loadtxt(distortion_matrix_file, dtype=float)

    return (camera_matrix, dist_matrix)

def undestortImage(image, mtx, dist, save_undestorted_file_path:str=None, alpha=0):

    # undistort
    #undistorted = cv2.undistort(image, mtx, dist, None, new_camera_mtx)
    undistorted = cv2.undistort(image, mtx, dist, None, mtx)


    if(save_undestorted_file_path != None):
        cv2.imwrite(save_undestorted_file_path, undistorted)

    return undistorted

def loadCameraHeight(camera_height_file:str)-> float:
    if not os.path.exists(camera_height_file):
        print("LoadCameraHeight.Error - File not found")
        exit()

    with open(camera_height_file, 'r') as file:
        rf = file.readline().strip()
        camera_height_mm = float(rf)

    print(f"Camera height : {camera_height_mm}")

    return camera_height_mm

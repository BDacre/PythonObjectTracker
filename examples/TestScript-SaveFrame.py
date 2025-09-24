import cv2
import os
from datetime import datetime


CAMERA_INDEX = 1 
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "SavedFrames")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Failed to open camera index {CAMERA_INDEX}.")
        return

    print("Press 's' to save the current frame. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Failed to read frame from camera.")
            break

        cv2.imshow('Camera', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            filename = os.path.join(OUTPUT_DIR, f"frame_{ts}.png")
            cv2.imwrite(filename, frame)
            print(f"Saved frame to: {filename}")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()



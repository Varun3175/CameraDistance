#C:/Users/Lenovo/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pip install mediapipeimport cv2
import mediapipe as mp
import cv2
import numpy as np
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles
from mediapipe.tasks.python import vision
from mediapipe.tasks import python

# Load the MediaPipe Pose model
base_options = python.BaseOptions(model_asset_path='pose_landmarker.task')
options = vision.PoseLandmarkerOptions(base_options=base_options, num_poses=1)
options.min_pose_detection_confidence = 0.5
options.min_pose_presence_confidence = 0.5
options.min_tracking_confidence = 0.5
detector = vision.PoseLandmarker.create_from_options(options)

# Load image using tkinter
from tkinter import Tk
from tkinter import filedialog
root = Tk()
root.withdraw()  # Hide the root window
file_path = filedialog.askopenfilename(title="Select an image", filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
if not file_path:
    print("No file selected. Using default image.")
    file_path = None # insert later
    exit()
img = cv2.imread(file_path)
if img is None:
    print("Failed to load the image. Please check the file.")
    exit()

rgb_image_np = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image_np)

# Run pose detection
detection_result = detector.detect(image)

#land marks
pose_landmarks_list = detection_result.pose_landmarks
pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
pose_connection_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)
# Draw the pose landmarks on the image
annotated_image = np.copy(img)

for pose_landmarks in pose_landmarks_list:
    drawing_utils.draw_landmarks(
        image = annotated_image,
        landmark_list = pose_landmarks,
        connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
        landmark_drawing_spec=pose_landmark_style,
        connection_drawing_spec=pose_connection_style)
    
# Display the annotated image and fit on screen
screen_res = 1280, 720
scale_width = screen_res[0] / annotated_image.shape[1]
scale_height = screen_res[1] / annotated_image.shape[0]
scale = min(scale_width, scale_height)
new_width = int(annotated_image.shape[1] * scale)
new_height = int(annotated_image.shape[0] * scale)
resized_image = cv2.resize(annotated_image, (new_width, new_height))
cv2.imshow('Pose Landmarks', resized_image)
cv2.waitKey(0)
cv2.destroyAllWindows()


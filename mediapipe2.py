#C:/Users/Lenovo/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pip install mediapipeimport cv2
import mediapipe as mp
import cv2
import numpy as np
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles
from mediapipe.tasks.python import vision
from mediapipe.tasks import python

import os

# Load the MediaPipe Pose model
base_options = python.BaseOptions(model_asset_path='pose_landmarker.task')
options = vision.PoseLandmarkerOptions(base_options=base_options, num_poses=1,output_segmentation_masks=True)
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

filename = os.path.basename(file_path)

rgb_image_np = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image_np)

# Run pose detection
detection_result = detector.detect(image)

#land marks
pose_landmarks_list = detection_result.pose_landmarks
pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
pose_connection_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)


# Draw the pose landmarks on the image
def draw_annotations(image, pose_landmarks_list):
    annotated_image = np.copy(image)
    for pose_landmarks in pose_landmarks_list:
        drawing_utils.draw_landmarks(
            image = annotated_image,
            landmark_list = pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=pose_landmark_style,
            connection_drawing_spec=pose_connection_style
            )
    return annotated_image

# create zero array of same shape as image
blank_image = np.zeros_like(img)
annotated_image = draw_annotations(img, pose_landmarks_list)

# draw annotation with numbers on a white image
# Draw landmark numbers on white background
def draw_annotations_with_numbers(image, pose_landmarks_list):

    annotated_image = np.copy(image)
    for pose_landmarks in pose_landmarks_list:
        drawing_utils.draw_landmarks(
            image = annotated_image,
            landmark_list = pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=pose_landmark_style,
            connection_drawing_spec=pose_connection_style
            )

    h, w, _ = image.shape

    for pose_landmarks in pose_landmarks_list:

        for idx, landmark in enumerate(pose_landmarks):

            x = int(landmark.x * w)
            y = int(landmark.y * h)

            # Draw circle
            cv2.circle(annotated_image, (x, y), 6, (0, 0, 255), -1)

            # White outline
            cv2.putText(
                annotated_image,
                str(idx),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                5
            )

            # Black inner text
            cv2.putText(
                annotated_image,
                str(idx),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2
            )

    return annotated_image


# White image
white_image = np.ones_like(img) * 255

annotated_image_with_numbers = draw_annotations_with_numbers(
    white_image,
    pose_landmarks_list
)

# Display the annotated image and fit on screen
def display_image(image):
    screen_res = 1200, 640
    scale_width = screen_res[0] / image.shape[1]
    scale_height = screen_res[1] / image.shape[0]
    scale = min(scale_width, scale_height)
    new_width = int(image.shape[1] * scale)
    new_height = int(image.shape[0] * scale)
    resized_image = cv2.resize(image, (new_width, new_height))
    cv2.imshow('Pose Landmarks', resized_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# crop the image to the bounding box of the detected pose
def crop_to_pose(image, pose_landmarks_list):
# Get image dimensions
    h, w, _ = image.shape

    # Collect all landmark coordinates
    x_coords = []
    y_coords = []

    for pose_landmarks in pose_landmarks_list:
        for landmark in pose_landmarks:
            x_coords.append(int(landmark.x * w))
            y_coords.append(int(landmark.y * h))

    # Bounding box
    x_min = max(min(x_coords) - 150, 0)
    y_min = max(min(y_coords) - 150, 0)

    x_max = min(max(x_coords) + 150, w)
    y_max = min(max(y_coords) + 150, h)

    # Crop image
    cropped_image = annotated_image[y_min:y_max, x_min:x_max]
    return cropped_image

cropped_image = crop_to_pose(annotated_image, pose_landmarks_list)
#display_image(cropped_image)

segmentation_mask = detection_result.segmentation_masks[0].numpy_view()
segmentation_mask = np.squeeze(segmentation_mask)

# Convert to 3‑channel uint8 image for visualization.
visualized_mask = (segmentation_mask * 255).astype(np.uint8)
visualized_mask = np.stack([visualized_mask]*3, axis=-1)
# Display the segmentation mask
#display_image(visualized_mask)

cropped_numbers = crop_to_pose(annotated_image_with_numbers, pose_landmarks_list)
display_image(cropped_numbers)

def write_images_to_disk(annotated_image, visualized_mask):
    #if writing fails give failure status
    success1 = cv2.imwrite(f'images/blank_annotated_{filename}', annotated_image)
    success2 = cv2.imwrite(f'images/segmentation_mask_{filename}', visualized_mask)
    success3 = cv2.imwrite(f'images/annotated_with_numbers_{filename}', cropped_numbers)
    print(f'Annotated image saved: {success1}, Segmentation mask saved: {success2}, Annotated with numbers saved: {success3}')

write_images_to_disk(annotated_image, visualized_mask)
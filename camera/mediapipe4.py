import os
import cv2
import numpy as np
import mediapipe as mp

from tkinter import Tk, filedialog
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles


# =========================================================
# CONFIG
# =========================================================

PADDING = 150
SCREEN_RES = (1200, 640)
MODEL_PATH = "pose_landmarker.task"


# =========================================================
# MEDIAPIPE SETUP
# =========================================================

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    num_poses=1,
    output_segmentation_masks=True
)

detector = vision.PoseLandmarker.create_from_options(options)


# =========================================================
# IMAGE LOADING
# =========================================================

def load_image():
    root = Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Image files", "*.jpg;*.jpeg;*.png")]
    )

    if not file_path:
        raise Exception("No image selected")

    image = cv2.imread(file_path)

    if image is None:
        raise Exception("Failed to load image")

    filename = os.path.basename(file_path)

    return image, filename


# =========================================================
# POSE DETECTION
# =========================================================

def detect_pose(image: np.ndarray):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect(mp_image)

    if not result.pose_landmarks:
        raise Exception("No pose detected")

    return result

def detect_pose_landmarks(image: np.ndarray):

    h, w = image.shape[:2]

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect(mp_image)

    if not result.pose_landmarks:
        raise Exception("No pose detected")

    landmarks = result.pose_landmarks[0]

    return landmarks, h, w


# =========================================================
# DRAWING
# =========================================================

def draw_landmarks(image, landmarks):
    output = image.copy()

    drawing_utils.draw_landmarks(
        image=output,
        landmark_list=landmarks,
        connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
        landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
        connection_drawing_spec=drawing_utils.DrawingSpec(
            color=(0, 255, 0),
            thickness=2
        )
    )

    return output


def draw_landmark_numbers(image, landmarks):
    output = image.copy()

    h, w = output.shape[:2]

    for idx, landmark in enumerate(landmarks):

        x = int(landmark.x * w)
        y = int(landmark.y * h)

        cv2.circle(output, (x, y), 6, (0, 0, 255), -1)

        cv2.putText(
            output,
            str(idx),
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            5
        )

        cv2.putText(
            output,
            str(idx),
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2
        )

    return output


# =========================================================
# SEGMENTATION
# =========================================================

def create_segmentation_mask(result):
    mask = result.segmentation_masks[0].numpy_view()

    mask = np.squeeze(mask)

    mask = (mask * 255).astype(np.uint8)

    mask = np.stack([mask] * 3, axis=-1)

    return mask


# =========================================================
# CROPPING
# =========================================================

def crop_to_pose(image, landmarks):
    h, w = image.shape[:2]

    x_coords = []
    y_coords = []

    for landmark in landmarks:
        x_coords.append(int(landmark.x * w))
        y_coords.append(int(landmark.y * h))

    x_min = max(min(x_coords) - PADDING, 0)
    y_min = max(min(y_coords) - PADDING, 0)

    x_max = min(max(x_coords) + PADDING, w)
    y_max = min(max(y_coords) + PADDING, h)

    return image[y_min:y_max, x_min:x_max]


# =========================================================
# DISPLAY
# =========================================================

def resize_for_screen(image):
    scale_width = SCREEN_RES[0] / image.shape[1]
    scale_height = SCREEN_RES[1] / image.shape[0]

    scale = min(scale_width, scale_height)

    new_width = int(image.shape[1] * scale)
    new_height = int(image.shape[0] * scale)

    return cv2.resize(image, (new_width, new_height))


def display_image(title, image):
    resized = resize_for_screen(image)

    cv2.imshow(title, resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# =========================================================
# SAVE
# =========================================================

def save_outputs(filename, annotated, mask, numbered):

    os.makedirs("images", exist_ok=True)

    cv2.imwrite(f"images/annotated_{filename}", annotated)

    cv2.imwrite(f"images/mask_{filename}", mask)

    cv2.imwrite(f"images/numbers_{filename}", numbered)

    print("Images saved successfully")


# =========================================================
# MAIN PIPELINE
# =========================================================

def main():

    image, filename = load_image()

    result = detect_pose(image)

    landmarks = result.pose_landmarks[0]

    # -----------------------------------------------------
    # Outputs
    # -----------------------------------------------------

    annotated = draw_landmarks(image, landmarks)

    white_background = np.ones_like(image) * 255

    numbered = draw_landmark_numbers(
        white_background,
        landmarks
    )

    segmentation_mask = create_segmentation_mask(result)

    # -----------------------------------------------------
    # Crops
    # -----------------------------------------------------

    cropped_annotated = crop_to_pose(
        annotated,
        landmarks
    )

    cropped_numbers = crop_to_pose(
        numbered,
        landmarks
    )

    # -----------------------------------------------------
    # Display
    # -----------------------------------------------------

    display_image("Annotated", cropped_annotated)

    display_image("Segmentation Mask", segmentation_mask)

    display_image("Landmark Numbers", cropped_numbers)

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    save_outputs(
        filename,
        annotated,
        segmentation_mask,
        numbered
    )


# =========================================================
# ENTRY
# =========================================================

if __name__ == "__main__":
    main()
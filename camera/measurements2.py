import numpy as np

from camera.geometry import (
    create_person_mask,
    landmark_to_pixel,
    scan_body_width
)


# =========================================================
# LANDMARK CONSTANTS
# =========================================================

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

LEFT_HIP = 23
RIGHT_HIP = 24


# =========================================================
# SHOULDER WIDTH
# =========================================================

def calculate_shoulder_width(
    person_mask,
    landmarks,
    image_shape
):

    h, w = image_shape[:2]

    # -----------------------------------------------------
    # Shoulder landmarks
    # -----------------------------------------------------

    left_shoulder = landmarks[LEFT_SHOULDER]

    right_shoulder = landmarks[RIGHT_SHOULDER]

    lx, ly = landmark_to_pixel(
        left_shoulder,
        w,
        h
    )

    rx, ry = landmark_to_pixel(
        right_shoulder,
        w,
        h
    )

    # -----------------------------------------------------
    # Scan line
    # -----------------------------------------------------

    y_scan = int((ly + ry) / 2)

    # -----------------------------------------------------
    # Width scan
    # -----------------------------------------------------

    width_pixels, left_edge, right_edge = (
        scan_body_width(
            person_mask,
            y_scan,
            lx,
            rx
        )
    )

    # -----------------------------------------------------
    # Mediapipe landmark distance
    # -----------------------------------------------------

    mediapipe_width_pixels = np.linalg.norm(
        [rx - lx, ry - ly]
    )

    return {
        "width_pixels": width_pixels,
        "mediapipe_width_pixels": mediapipe_width_pixels,
        "left_edge": left_edge,
        "right_edge": right_edge,
        "y_scan": y_scan
    }


# =========================================================
# WAIST WIDTH
# =========================================================

def calculate_waist_width(
    person_mask,
    landmarks,
    image_shape
):

    h, w = image_shape[:2]

    # -----------------------------------------------------
    # Hip landmarks
    # -----------------------------------------------------

    left_hip = landmarks[LEFT_HIP]

    right_hip = landmarks[RIGHT_HIP]

    lx, ly = landmark_to_pixel(
        left_hip,
        w,
        h
    )

    rx, ry = landmark_to_pixel(
        right_hip,
        w,
        h
    )

    # -----------------------------------------------------
    # Waist scan line
    # -----------------------------------------------------

    y_scan = int((ly + ry) / 2) - 40

    # -----------------------------------------------------
    # Width scan
    # -----------------------------------------------------

    width_pixels, left_edge, right_edge = (
        scan_body_width(
            person_mask,
            y_scan,
            lx,
            rx
        )
    )

    return {
        "width_pixels": width_pixels,
        "left_edge": left_edge,
        "right_edge": right_edge,
        "y_scan": y_scan
    }


# =========================================================
# PERSON HEIGHT
# =========================================================

def calculate_person_height(person_mask):

    rows_with_person = np.any(
        person_mask,
        axis=1
    )

    if not np.any(rows_with_person):
        raise Exception("No person detected")

    top_y = np.argmax(rows_with_person)

    bottom_y = (
        len(rows_with_person)
        - 1
        - np.argmax(rows_with_person[::-1])
    )

    height_pixels = bottom_y - top_y

    return {
        "height_pixels": height_pixels,
        "top_y": top_y,
        "bottom_y": bottom_y
    }


# =========================================================
# SCALING
# =========================================================

def pixels_to_cm(
    pixels,
    real_height_cm,
    height_pixels
):

    cm_per_pixel = (
        real_height_cm / height_pixels
    )

    return pixels * cm_per_pixel


# =========================================================
# FULL BODY ANALYSIS
# =========================================================

def analyze_body(
    person_mask,
    landmarks,
    image_shape,
    real_height_cm=165.0
):

    # -----------------------------------------------------
    # Measurements
    # -----------------------------------------------------

    shoulder = calculate_shoulder_width(
        person_mask,
        landmarks,
        image_shape
    )

    waist = calculate_waist_width(
        person_mask,
        landmarks,
        image_shape
    )

    height = calculate_person_height(
        person_mask
    )

    # -----------------------------------------------------
    # Convert to centimeters
    # -----------------------------------------------------

    shoulder_cm = pixels_to_cm(
        shoulder["width_pixels"],
        real_height_cm,
        height["height_pixels"]
    )

    waist_cm = pixels_to_cm(
        waist["width_pixels"],
        real_height_cm,
        height["height_pixels"]
    )

    # -----------------------------------------------------
    # Final output
    # -----------------------------------------------------

    return {
        "shoulder": shoulder,
        "waist": waist,
        "height": height,
        "shoulder_cm": shoulder_cm,
        "waist_cm": waist_cm
    }
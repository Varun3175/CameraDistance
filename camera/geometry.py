import cv2
import numpy as np
import mediapipe as mp
import camera.mediapipe4 as cust_mp


def create_person_mask(result):

    mask = result.segmentation_masks[0].numpy_view()

    mask = np.squeeze(mask)

    binary_mask = mask > 0.5

    return binary_mask

def landmark_to_pixel(landmark, w, h):

    x = int(landmark.x * w)
    y = int(landmark.y * h)

    return x, y

def scan_body_width(
    person_mask,
    y_scan,
    left_start_x,
    right_start_x
):

    h, w = person_mask.shape

    left_edge = left_start_x

    while (
        left_edge > 0
        and person_mask[y_scan, left_edge]
    ):
        left_edge -= 1

    right_edge = right_start_x

    while (
        right_edge < w - 1
        and person_mask[y_scan, right_edge]
    ):
        right_edge += 1

    width_pixels = right_edge - left_edge

    return width_pixels, left_edge, right_edge

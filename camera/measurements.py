import cv2
import mediapipe as mp
import numpy as np
import camera.mediapipe3 as mediapipe3

def calculate_shoulder_width(image_path):

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)

    h, w = image.shape[:2]

    # Convert for mediapipe task API
    rgb_image_np = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image_np
    )

    # Use detector from mediapipe3.py
    pose_result = mediapipe3.detector.detect(mp_image)

    if not pose_result.pose_landmarks:
        raise Exception("No pose detected")

    pose_landmarks = pose_result.pose_landmarks[0]

    # Landmark indices:
    # 11 = LEFT_SHOULDER
    # 12 = RIGHT_SHOULDER
    left_shoulder = pose_landmarks[11]
    right_shoulder = pose_landmarks[12]

    lx = int(left_shoulder.x * w)
    ly = int(left_shoulder.y * h)

    rx = int(right_shoulder.x * w)
    ry = int(right_shoulder.y * h)

    # Shoulder scan height
    y_scan = int((ly + ry) / 2)

    # White-background segmentation assumption
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Person pixels = non-white
    person_mask = gray < 245
    cv2.imwrite("person_mask_d.png", person_mask.astype(np.uint8) * 255)

    mp_shoulder_width = np.linalg.norm([rx - lx, ry - ly])
    print(f"Mediapipe shoulder width (pixels): {mp_shoulder_width:.2f}")

    # Scan outward from landmark points
    left_edge = lx
    while left_edge > 0 and person_mask[y_scan, left_edge]:
        left_edge -= 1

    right_edge = rx
    while right_edge < w - 1 and person_mask[y_scan, right_edge]:
        right_edge += 1

    shoulder_width_pixels = right_edge - left_edge

    # ---------------- Visualization ----------------
    vis = image.copy()

    # Mediapipe shoulder points
    cv2.circle(vis, (lx, ly), 8, (255, 0, 0), -1)
    cv2.circle(vis, (rx, ry), 8, (255, 0, 0), -1)

    # End-to-end shoulder width
    cv2.line(
        vis,
        (left_edge, y_scan),
        (right_edge, y_scan),
        (0, 0, 255),
        3
    )



    # Draw vertical lines at the detected person edges (full image height)
    cv2.line(
        vis,
        (left_edge, 0),
        (left_edge, h - 1),
        (0, 255, 255),
        1
    )
    cv2.line(
        vis,
        (right_edge, 0),
        (right_edge, h - 1),
        (0, 255, 255),
        1
    )


    # Debug: print edge positions
    print(f"Shoulder X: left={lx}, right={rx}")
    print(f"Edge X: left={left_edge}, right={right_edge}")
    print(f"Person mask at y_scan={y_scan}: {person_mask[y_scan, lx:rx+1]}")

    # Mark endpoints
    cv2.circle(vis, (left_edge, y_scan), 8, (0, 255, 0), -1)
    cv2.circle(vis, (right_edge, y_scan), 8, (0, 255, 0), -1)

    cv2.imwrite("shoulder_width_vis.png", vis)

    screen_size = (1200, 600)
    scale_width = screen_size[0] / vis.shape[1]
    scale_height = screen_size[1] / vis.shape[0]
    scale = min(scale_width, scale_height)
    new_width = int(vis.shape[1] * scale)
    new_height = int(vis.shape[0] * scale)
    resized_vis = cv2.resize(vis, (new_width, new_height))

    print(f"Dimensions of resized_vis are {new_height} x {new_width}")

    # Create resizable window
    cv2.namedWindow("Shoulder Width", cv2.WINDOW_NORMAL)

    # Explicitly set window size
    cv2.resizeWindow("Shoulder Width", new_width, new_height)

    cv2.imshow("Shoulder Width", resized_vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Shoulder width (pixels):", shoulder_width_pixels)

    return shoulder_width_pixels, mp_shoulder_width

def calculate_shoulder_width_from_image(image: np.ndarray):
    h, w = image.shape[:2]

    rgb_image_np = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image_np)

    pose_result = mediapipe3.detector.detect(mp_image)
    if not pose_result.pose_landmarks:
        raise Exception("No pose detected")

    pose_landmarks = pose_result.pose_landmarks[0]
    left_shoulder = pose_landmarks[11]
    right_shoulder = pose_landmarks[12]

    lx = int(left_shoulder.x * w)
    ly = int(left_shoulder.y * h)
    rx = int(right_shoulder.x * w)
    ry = int(right_shoulder.y * h)

    y_scan = int((ly + ry) / 2)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    person_mask = gray < 245

    left_edge = lx
    while left_edge > 0 and person_mask[y_scan, left_edge]:
        left_edge -= 1

    right_edge = rx
    while right_edge < w - 1 and person_mask[y_scan, right_edge]:
        right_edge += 1

    shoulder_width_pixels = right_edge - left_edge
    mp_shoulder_width = np.linalg.norm([rx - lx, ry - ly])

    return shoulder_width_pixels, mp_shoulder_width

def person_height(image_path):

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)

    h, w = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Person = non-white pixels
    person_mask = gray < 245

    # Find rows that contain person pixels
    rows_with_person = np.any(person_mask, axis=1)

    if not np.any(rows_with_person):
        raise Exception("No person detected")

    # Top of head and bottom of feet
    top_y = np.argmax(rows_with_person)

    bottom_y = (
        len(rows_with_person)
        - 1
        - np.argmax(rows_with_person[::-1])
    )

    height_pixels = bottom_y - top_y
    """
    # ---------------- Visualization ----------------
    vis = image.copy()

    center_x = w // 2

    # Draw height line
    cv2.line(
        vis,
        (center_x, top_y),
        (center_x, bottom_y),
        (0, 0, 255),
        3
    )

    # Endpoints
    cv2.circle(vis, (center_x, top_y), 8, (0, 255, 0), -1)
    cv2.circle(vis, (center_x, bottom_y), 8, (0, 255, 0), -1)

    cv2.imshow("Person Height", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    """

    print("Person height (pixels):", height_pixels)

    return height_pixels

def person_height_from_image(image: np.ndarray):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    person_mask = gray < 245
    rows_with_person = np.any(person_mask, axis=1)
    if not np.any(rows_with_person):
        raise Exception("No person detected")
    top_y = np.argmax(rows_with_person)
    bottom_y = len(rows_with_person) - 1 - np.argmax(rows_with_person[::-1])
    return bottom_y - top_y
    

def analyze_image(image: np.ndarray, real_height_cm: float = 165.0):
    shoulder_px, mp_shoulder_px = calculate_shoulder_width_from_image(image)
    height_px = person_height_from_image(image)
    cm_per_pixel = real_height_cm / height_px
    shoulder_width_cm = shoulder_px * cm_per_pixel
    return {
        "shoulder_pixels": shoulder_px,
        "mediapipe_shoulder_pixels": mp_shoulder_px,
        "height_pixels": height_px,
        "shoulder_width_cm": shoulder_width_cm
    }

def main():
    import sys

    image_path = sys.argv[1] if len(sys.argv) > 1 else 'input.jpg'
    shoulder_pixels, mp_shoulders = calculate_shoulder_width(image_path)
    height_pixels = person_height(image_path)
    real_height = 165  # cm, average height for scaling
    cm_per_pixel = real_height / height_pixels
    shoulder_width_cm = shoulder_pixels * cm_per_pixel
    mp_shoulder_width_cm = mp_shoulders * cm_per_pixel
    print(f"Estimated shoulder width: {shoulder_width_cm:.2f} cm")
    print(f"Mediapipe shoulder width: {mp_shoulder_width_cm:.2f} cm")

if __name__ == '__main__':
    main()
# Automatic A4 book corner detection
import argparse
import cv2
import numpy as np


def order_corners(pts):
    pts = pts.reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[2] = pts[np.argmax(s)]  # bottom-right
    ordered[1] = pts[np.argmin(diff)]  # top-right
    ordered[3] = pts[np.argmax(diff)]  # bottom-left
    return ordered


def find_book_corners(image, debug=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edged = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 1000:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        if debug:
            print(f"contour area={area}, approx points={len(approx)}")

        if len(approx) == 4:
            return order_corners(approx)

    # fallback: use the largest contour's bounding box
    if contours:
        x, y, w, h = cv2.boundingRect(contours[0])
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)

    return None


def draw_corners(image, corners):
    drawn = image.copy()
    if corners is not None:
        for i, (x, y) in enumerate(corners.astype(int)):
            cv2.circle(drawn, (x, y), 8, (0, 255, 0), -1)
            cv2.putText(drawn, str(i + 1), (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.polylines(drawn, [corners.astype(int)], True, (0, 255, 0), 2)
    return drawn


def warp_to_a4(image, corners, width=595, height=842):
    if corners is None:
        return None
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(image, M, (width, height))


def main():
    parser = argparse.ArgumentParser(description='Detect book corners in an image and optionally warp to A4.')
    parser.add_argument('image', nargs='?', default='images/1.jpg', help='Input image path')
    parser.add_argument('--debug', action='store_true', help='Print debug information')
    parser.add_argument('--warp', action='store_true', help='Warp the detected book to A4 aspect ratio')
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f'Cannot load image: {args.image}')

    corners = find_book_corners(image, debug=args.debug)
    if corners is None:
        print('No book-like quadrilateral found.')
        return

    preview = draw_corners(image, corners)
    cv2.imshow('Detected corners', preview)

    if args.warp:
        warped = warp_to_a4(image, corners)
        if warped is not None:
            cv2.imshow('Warped A4 book', warped)

    print('Corners:')
    for i, (x, y) in enumerate(corners.astype(int)):
        print(f'  {i + 1}: ({x}, {y})')

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()


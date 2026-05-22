from ultralytics import YOLO
import cv2
import numpy as np


def segment_person(image_path, output_path='segmented_person.png'):
    model = YOLO('yolov8s-seg.pt')
    results = model(image_path, classes=0)

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f'Could not open image: {image_path}')

    # White background
    white_bg = np.ones_like(image) * 255

    if results and results[0].masks is not None:

        

        # Get original image dimensions
        h, w = image.shape[:2]

        # Combined mask for all detected persons
        combined_mask = np.zeros((h, w), dtype=bool)

        for mask in results[0].masks.data:

            # Convert tensor to numpy
            seg_mask = mask.cpu().numpy()

            # Resize mask to original image size
            seg_mask = cv2.resize(
                seg_mask,
                (w, h),
                interpolation=cv2.INTER_NEAREST
            )

            # Convert to boolean mask
            seg_mask = seg_mask > 0.5

            combined_mask |= seg_mask

            # Copy only person pixels to white background
            white_bg[combined_mask] = image[combined_mask]

    #blended = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
    cv2.imwrite(output_path, white_bg)

    cv2.imshow('Person Segmentation', white_bg)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return output_path


if __name__ == '__main__':
    import sys

    image_path = sys.argv[1] if len(sys.argv) > 1 else 'input.jpg'
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'segmented_person.png'

    result_path = segment_person(image_path, output_path)
    print(result_path)
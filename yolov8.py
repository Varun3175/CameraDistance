import cv2
import numpy as np
from ultralytics import YOLO

def calculate_camera_height(image_path):
    # 1. Load the pre-trained YOLOv8 model (automatically downloads on first run)
    # This model detects standard objects like 'book' out of the box
    model = YOLO("yolov8n.pt") 
    
    # 2. Load the image to get total resolution
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not load image. Check the path.")
        return
        
    img_height, img_width, _ = image.shape
    print(f"Total Image Resolution: {img_width}x{img_height} pixels")
    
    # 3. Run AI Inference
    results = model(image)
    
    book_box = None
    
    # 4. Filter detections specifically for a 'book'
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            
            if class_name == 'person':
                # Get bounding box coordinates: [xmin, ymin, xmax, ymax]
                book_box = box.xyxy[0].cpu().numpy()
                break # Take the highest confidence book detected
                
    if book_box is None:
        print("AI status: Could not clearly identify a book. Try a cleaner background or better lighting.")
        return

    # 5. Extract dimensions of the detected book
    x1, y1, x2, y2 = book_box
    book_pixel_width = x2 - x1
    book_pixel_height = y2 - y1
    
    print(f"\n--- AI Detection Successful ---")
    print(f"Book Location in Image: Left={int(x1)}, Top={int(y1)}, Right={int(x2)}, Bottom={int(y2)}")
    print(f"Book Width in Pixels: {book_pixel_width:.2f} px")
    print(f"Book Height in Pixels: {book_pixel_height:.2f} px")
    
    # 6. Apply Trigonometry & Camera Physics
    # Based on your 25mm equivalent focal length and A4 dimensions (21cm x 29.7cm)
    # Standard 35mm sensor width reference is 36mm
    FOCAL_LENGTH_35MM = 25.0  # mm
    SENSOR_WIDTH_35MM = 36.0  # mm
    A4_SHORT_EDGE_CM = 165.0   # cm
    
    # Calculate what percentage of the full image width the book occupies
    frame_fraction = book_pixel_width / img_width
    
    # Formula: Height = (Real_Size * Focal_Length) / (Sensor_Size * Frame_Fraction)
    estimated_height_cm = (A4_SHORT_EDGE_CM * FOCAL_LENGTH_35MM) / (SENSOR_WIDTH_35MM * frame_fraction)
    
    print(f"\n--- Final Result ---")
    print(f"The camera was approximately {estimated_height_cm:.2f} cm ({estimated_height_cm/2.54:.1f} inches) away from the book.")

# Example usage:
# Replace 'your_book_image.jpg' with the actual path to your file
calculate_camera_height("images/front.jpg")
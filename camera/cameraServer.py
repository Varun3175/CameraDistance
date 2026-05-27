# in graphs.py (or server.py)
from fastapi import FastAPI, UploadFile, File, Response, HTTPException
import numpy as np
import shutil
import cv2
from camera.mediapipe4 import process_np_image 
import camera.measurements as m

 # import function above

app = FastAPI()

@app.post("/upload_image")
async def upload_image(file: UploadFile = File(...)):
    """
    Endpoint to upload an image file.

    Accepts an image file via POST request, saves it locally, and returns a success status with the filename.
    """
    # Save the file locally or process it
    with open(f"uploaded_{file.filename}", "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    return {"status": "success", "filename": file.filename}

def decode_uploaded_image(data: bytes):
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img

@app.post("/process_image")
async def process_image(file: UploadFile = File(...), real_height_cm: float = 165.0):
    data = await file.read()
    img = decode_uploaded_image(data)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    # Annotated image bytes
    mask_bytes = process_np_image(img)
    mask = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_COLOR)

    # Measurement results
    shoulder_px, mp_shoulder_px = m.calculate_shoulder_width_from_image(mask)
    height_px = m.person_height_from_image(mask)

    # optional: convert to cm if height is usable
    shoulder_width_cm = None
    try:
        cm_per_pixel = real_height_cm / height_px
        shoulder_width_cm = shoulder_px * cm_per_pixel
    except Exception:
        pass

    return Response(
        content=mask,
        media_type="image/png",
        headers={
            "X-Shoulder-Pixels": str(shoulder_px),
            "X-MP-Shoulder-Pixels": str(mp_shoulder_px),
            "X-Height-Pixels": str(height_px),
            "X-Shoulder-Width-CM": str(shoulder_width_cm) if shoulder_width_cm is not None else "N/A"
        }
    )
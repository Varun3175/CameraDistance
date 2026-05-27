from fastapi import FastAPI, UploadFile, File, Response, HTTPException

import cv2
import numpy as np

from camera.mediapipe4 import (
    detect_pose,
    create_segmentation_mask
)

from camera.geometry import create_person_mask

import camera.measurements2 as m


app = FastAPI()


# =========================================================
# IMAGE DECODING
# =========================================================

def decode_uploaded_image(data: bytes):

    nparr = np.frombuffer(data, np.uint8)

    image = cv2.imdecode(
        nparr,
        cv2.IMREAD_COLOR
    )

    return image


# =========================================================
# API
# =========================================================

@app.post("/process_image")
async def process_image(
    file: UploadFile = File(...),
    real_height_cm: float = 165.0
):

    # -----------------------------------------------------
    # Read uploaded image
    # -----------------------------------------------------

    data = await file.read()
    name = file.filename

    image = decode_uploaded_image(data)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )

    # -----------------------------------------------------
    # Pose detection
    # -----------------------------------------------------

    try:
        result = detect_pose(image)
        landmarks = result.pose_landmarks[0]

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    # -----------------------------------------------------
    # Segmentation mask
    # -----------------------------------------------------

    person_mask = create_person_mask(result)

    visual_mask = create_segmentation_mask(result)

    # -----------------------------------------------------
    # Measurements
    # -----------------------------------------------------

    analysis = m.analyze_body(
    person_mask,
    landmarks,
    image.shape,
    real_height_cm
    )

    # -----------------------------------------------------
    # Encode mask to PNG
    # -----------------------------------------------------

    success, png_buffer = cv2.imencode(".png", visual_mask)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode image")


    # -----------------------------------------------------
    # Return response
    # -----------------------------------------------------

    return Response(
        content=png_buffer.tobytes(),
        media_type="image/png",
        headers={
            "X-Image-Name": name,
    "X-Shoulder-Pixels":
        str(analysis["shoulder"]["width_pixels"]),

    "X-MP-Shoulder-Pixels":
        str(
            analysis["shoulder"][
                "mediapipe_width_pixels"
            ]
        ),

    "X-Waist-Pixels":
        str(analysis["waist"]["width_pixels"]),

    "X-Height-Pixels":
        str(
            analysis["height"][
                "height_pixels"
            ]
        ),

    "X-Shoulder-Width-CM":
        str(analysis["shoulder_cm"]),

    "X-Waist-Width-CM":
        str(analysis["waist_cm"])
    }
    )
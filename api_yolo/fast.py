import base64
import io
import json

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile, responses
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

from egg_hunt.config import YOLO_MODEL_PATH
from egg_hunt.image_utils import crop_from_bbox, load_image

def _chunks(data: bytes, size: int = 1024 * 1024):
    for i in range(0, len(data), size):
        yield data[i:i + size]


def image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = YOLO(str(YOLO_MODEL_PATH))
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def root():
    return {"message": "Welcome to Egg Hunt YOLO!"}


@app.post("/predict")
async def predict_endpoint(img: UploadFile = File(...)):
    image_bytes = await img.read()

    try:
        image = load_image(image_bytes)
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(
            status_code=400,
            detail="Upload a valid image.",
        ) from error

    result = app.state.model.predict(image, verbose=False)[0]
    annotated_image = Image.fromarray(result.plot()[:, :, ::-1].copy())
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            x1 = max(0, min(image.width, x1))
            y1 = max(0, min(image.height, y1))
            x2 = max(0, min(image.width, x2))
            y2 = max(0, min(image.height, y2))

            if x1 >= x2 or y1 >= y2:
                continue

            crop = crop_from_bbox(
                image,
                [x1, y1, x2 - x1, y2 - y1],
            )
            class_id = int(box.cls[0].item())

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "crop_image": image_to_base64(crop),
                "species": result.names[class_id],
                "confidence": float(box.conf[0].item()),
            })

    payload = json.dumps({
        "annotated_image": image_to_base64(annotated_image),
        "detections": detections,
    }).encode("utf-8")
    return responses.StreamingResponse(_chunks(payload), media_type="application/json")

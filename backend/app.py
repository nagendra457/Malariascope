
import json
import logging
import tempfile
import os
from pathlib import Path

import cv2
import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from gradio_client import Client, handle_file

from backend.yolo_detector import detect
from backend.auth import router as auth_router
from backend.admin import router as admin_router
from backend.report_verification import router as report_verification_router


# --------------------------------------------------
# Logging and configuration
# --------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent

HF_SPACE = "nagendrasidi/MalariaScope"

CLASSIFICATION_MODELS = [
    "custom_cnn",
    "resnet18",
    "resnet50",
    "mobilenet_v2",
    "efficientnet_b0",
]

DISPLAY = {
    "custom_cnn": "Custom CNN",
    "resnet18": "ResNet-18",
    "resnet50": "ResNet-50",
    "mobilenet_v2": "MobileNetV2",
    "efficientnet_b0": "EfficientNet-B0",
}

_hf_client = None


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(title="Malaria Parasite Classifier")

# Allow the packaged Capacitor mobile application to access the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://localhost",
        "http://localhost",
        "capacitor://localhost",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Preserve authentication and admin functionality
app.include_router(auth_router)
app.include_router(admin_router)

app.include_router(report_verification_router)

# Frontend static files
app.mount(
    "/static",
    StaticFiles(directory=ROOT / "frontend"),
    name="static"
)


# --------------------------------------------------
# Hugging Face client with authentication
# --------------------------------------------------

def get_hf_client():
    global _hf_client

    if _hf_client is None:
        hf_token = os.getenv("HF_TOKEN")

        if not hf_token:
            raise RuntimeError(
                "HF_TOKEN environment variable is not configured."
            )

        logger.info(
            "Connecting to Hugging Face Space: %s",
            HF_SPACE
        )

        _hf_client = Client(
            HF_SPACE,
            token=hf_token,
            verbose=False,
            httpx_kwargs={"timeout": 600}
        )

    return _hf_client


def classify_with_hf(image_path):
    client = get_hf_client()

    return client.predict(
        image=handle_file(str(image_path)),
        api_name="/predict_image"
    )


# --------------------------------------------------
# Homepage
# --------------------------------------------------

@app.get("/")
def index():
    return FileResponse(
        ROOT / "frontend" / "index.html"
    )


# --------------------------------------------------
# Available classification models
# --------------------------------------------------

@app.get("/api/models")
def models():
    return {
        "available": CLASSIFICATION_MODELS,
        "display": DISPLAY,
        "all": CLASSIFICATION_MODELS
    }


# --------------------------------------------------
# Research results
# --------------------------------------------------

@app.get("/api/results")
def results():
    result_file = ROOT / "results" / "summary.json"

    if result_file.exists():
        return json.loads(result_file.read_text())

    return {"models": []}


# --------------------------------------------------
# Malaria classification through Hugging Face
# --------------------------------------------------

@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    model: str = Form("all")
):

    # Validate selected model
    if model != "all" and model not in CLASSIFICATION_MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model}' is not available."
        )

    # Read uploaded image
    data = await file.read()

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Please upload an image."
        )

    # Validate image size
    if len(data) > 10_000_000:
        raise HTTPException(
            status_code=413,
            detail="Image is larger than 10 MB."
        )

    # Validate image format/content
    arr = cv2.imdecode(
        np.frombuffer(data, np.uint8),
        cv2.IMREAD_COLOR
    )

    if arr is None:
        raise HTTPException(
            status_code=400,
            detail="That file is not a readable image. Upload a PNG or JPG."
        )

    # Prepare temporary image
    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        suffix = ".jpg"

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp:
            temp.write(data)
            temp_path = Path(temp.name)

        logger.info(
            "Sending image to Hugging Face. Selected model: %s",
            model
        )

        # Run blocking Gradio client outside the async event loop
        result = await run_in_threadpool(
            classify_with_hf,
            temp_path
        )

        # Validate Hugging Face response
        if (
            not isinstance(result, (tuple, list))
            or len(result) < 1
            or not isinstance(result[0], dict)
        ):
            raise RuntimeError(
                "Unexpected response from Hugging Face."
            )

        output = result[0]

        # Filter response when one model is selected
        if model != "all":

            matching = [
                prediction
                for prediction in output.get("predictions", [])
                if prediction.get("model") == model
            ]

            if not matching:
                raise RuntimeError(
                    f"No prediction returned for {model}."
                )

            selected = matching[0]

            output = {
                **output,
                "predictions": matching,
                "ensemble": {
                    "label": selected["label"],
                    "confidence": selected["confidence"],
                    "probs": selected["probs"]
                }
            }

        logger.info(
            "Hugging Face classification completed successfully."
        )

        return output

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Hugging Face classification failed."
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Classification service is temporarily unavailable. "
                "Please try again."
            )
        )

    finally:
        # Always clean temporary image
        if temp_path and temp_path.exists():
            temp_path.unlink()


# --------------------------------------------------
# YOLO object detection
# --------------------------------------------------

@app.post("/api/detect")
async def detect_image(
    file: UploadFile = File(...)
):

    suffix = Path(file.filename or "").suffix
    temp_path = Path("temp_yolo" + suffix)

    try:
        contents = await file.read()

        temp_path.write_bytes(contents)

        detections = detect(str(temp_path))

        return {
            "success": True,
            "detections": detections,
            "count": len(detections)
        }

    finally:
        if temp_path.exists():
            temp_path.unlink()

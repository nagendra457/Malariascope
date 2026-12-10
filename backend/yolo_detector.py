from pathlib import Path

# YOLO model path
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "yolo_best.pt"
)

CLASS_NAMES = {
    0: "difficult",
    1: "gametocyte",
    2: "leukocyte",
    3: "rbc",
    4: "ring",
    5: "schizont",
    6: "trophozoite",
}

# Load the model only when detection is requested
model = None


def get_model():
    global model

    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {MODEL_PATH}"
            )

        from ultralytics import YOLO

        model = YOLO(str(MODEL_PATH))

    return model


def detect(image_path: str):
    current_model = get_model()

    results = current_model.predict(
        source=image_path,
        conf=0.25,
        verbose=False
    )

    result = results[0]
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "class_id": cls_id,
                "class_name": CLASS_NAMES.get(cls_id, str(cls_id)),
                "confidence": round(confidence, 4),
                "box": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2),
                ],
            })

    return detections

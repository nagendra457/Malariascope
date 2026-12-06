
from pathlib import Path
from ultralytics import YOLO

# YOLO model path
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "yolo_best.pt"
)

# Load trained YOLO model
model = YOLO(str(MODEL_PATH))

CLASS_NAMES = {
    0: "difficult",
    1: "gametocyte",
    2: "leukocyte",
    3: "rbc",
    4: "ring",
    5: "schizont",
    6: "trophozoite",
}


def detect(image_path: str):
    results = model.predict(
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

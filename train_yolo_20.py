from ultralytics import YOLO

# YOLO11n base model
model = YOLO("yolo11n.pt")

# Train for 20 epochs using the existing dataset
model.train(
    data=r"C:\Users\siddi\OneDrive\Attachments\Desktop\Malaria Detection.v8i.yolov8\data.yaml",
    epochs=20,
    imgsz=640,
    batch=8,
    workers=2,
    patience=15,
    project=r"C:\Users\siddi\OneDrive\Attachments\Desktop\malaria-classification\runs\malaria",
    name="yolo11n_20epochs",
    exist_ok=True
)
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data=r"C:\Users\siddi\Downloads\Malaria Detection.v8i.yolov8\data.yaml",
    epochs=10,
    imgsz=640,
    batch=4,
    device="cpu"
)
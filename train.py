from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # smallest model for slow PCs

model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    workers=2
)


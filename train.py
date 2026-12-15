from ultralytics import YOLO

# 1. Подготовьте датасет в формате YOLO:
#    dataset/
#      images/train, images/val
#      labels/train, labels/val
#      data.yaml  (nc=3, names: ['person', 'helmet', 'vest'])
#
#    data.yaml:
#    path: ./dataset
#    train: images/train
#    val: images/val
#    names:
#      0: person
#      1: helmet
#      2: vest

model = YOLO("yolov8n.pt")  # стартуем с COCO-весов
model.train(
    data="dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,          # 0 — GPU, "cpu" — CPU
    project="runs",
    name="ppe",
)
# После обучения веса будут в runs/ppe/weights/best.pt
# Замените MODEL_PATH = "runs/ppe/weights/best.pt" в detect.py
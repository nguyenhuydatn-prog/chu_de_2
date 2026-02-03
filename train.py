from ultralytics import YOLO

model = YOLO('yolov8n.pt') 
results = model.train(
    data='C:/Users/Quoc Anh/Tài liệu/chu_de_2/dataset/data.yaml', 
    epochs=50, 
    imgsz=640, 
    batch=6,
    name='classroom_model' # Tên folder lưu kết quả
)
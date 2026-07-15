from fastapi import FastAPI, File, UploadFile
import torch
import torchvision
import cv2
import numpy as np
import io
from PIL import Image

app = FastAPI(title="Object Detection API", version="1.0")

# Load model standar untuk demo (mendeteksi 90 kelas COCO)
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
model.eval()

# Daftar kelas standar COCO (singkat)
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow'
]

@app.get("/")
def root():
    return {"message": "API Object Detection Aktif! Gunakan endpoint /detect"}

@app.post("/detect")
async def detect_objects(file: UploadFile = File(...)):
    # Baca gambar
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    
    # Transformasi tensor
    transform = torchvision.transforms.ToTensor()
    img_tensor = transform(image).unsqueeze(0)
    
    # Inferensi
    with torch.no_grad():
        prediction = model(img_tensor)[0]
    
    # Parsing hasil
    results = []
    for i in range(len(prediction['boxes'])):
        score = prediction['scores'][i].item()
        if score > 0.5: # Threshold dasar
            box = prediction['boxes'][i].tolist()
            class_id = prediction['labels'][i].item()
            class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"Objek {class_id}"
            
            results.append({
                "class_name": class_name,
                "score": round(score, 3),
                "box": [round(b, 1) for b in box]
            })
            
    return {"status": "success", "detections": results}

# Cara menjalankan: uvicorn lab2_api:app --reload
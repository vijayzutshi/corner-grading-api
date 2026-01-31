import requests
import shutil
import uuid
import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import timm
from typing import Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# =============================
# FASTAPI APP
# =============================
app = FastAPI(title="Corner Grading API")

# =============================
# MODEL ARCHITECTURE
# =============================
class ViTCornerClassifier(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model("vit_base_patch16_384", pretrained=False)
        self.backbone.head = torch.nn.Linear(768, num_classes)

    def forward(self, x):
        return self.backbone(x)

# =============================
# MODEL LOADING (lazy, once)
# =============================
corner_model = None

def load_corner_model():
    global corner_model
    if corner_model is None:
        model = ViTCornerClassifier(num_classes=16)
        model.load_state_dict(torch.load("vit_corner_classifier.pt", map_location="cpu"))
        model.eval()
        corner_model = model
    return corner_model

# =============================
# REQUEST SCHEMA
# =============================
class GradeRequest(BaseModel):
    front_image_url: str
    back_image_url: str
    card_id: str

# =============================
# IMAGE DOWNLOAD
# =============================
def download_image(url: str) -> str:
    filename = f"{uuid.uuid4().hex}.png"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, stream=True, headers=headers, timeout=20)

    if response.status_code == 200:
        with open(filename, "wb") as out_file:
            shutil.copyfileobj(response.raw, out_file)
        return filename
    else:
        raise Exception(f"Failed to download image: {url}")

# =============================
# CORNER EXTRACTION
# =============================
def extract_corners_from_image(image_path: str) -> Dict:
    img = cv2.imread(image_path)
    if img is None:
        raise Exception("Could not read image")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        raise Exception("No contours found")

    contour = max(contours, key=cv2.contourArea)
    epsilon = 0.02 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)

    if len(approx) != 4:
        raise Exception("Card outline not detected")

    corners = approx.reshape(4, 2)
    return corners

# =============================
# CORNER GRADING
# =============================
def classify_corner(model, corner_crop):
    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
    ])
    corner_crop = Image.fromarray(corner_crop)
    corner_crop = transform(corner_crop).unsqueeze(0)

    with torch.no_grad():
        output = model(corner_crop)
        probs = torch.softmax(output, dim=1)[0]
        confidence, label_idx = torch.max(probs, dim=0)

    labels = ["sharp", "soft", "whitening", "other"]
    return labels[label_idx.item()], float(confidence.item())

def grade_corners(front_path: str, back_path: str) -> Dict:
    model = load_corner_model()

    front_corners = extract_corners_from_image(front_path)

    results = {}
    img = cv2.imread(front_path)

    for i, name in enumerate(["top_left", "top_right", "bottom_left", "bottom_right"]):
        x, y = front_corners[i]
        crop = img[y-50:y+50, x-50:x+50]

        if crop.size == 0:
            continue

        label, conf = classify_corner(model, crop)
        results[name] = {"label": label, "confidence": conf}

    sharp_count = sum(1 for c in results.values() if c["label"] == "sharp")
    final_grade = "Gem Mint" if sharp_count == 4 else "Mint" if sharp_count == 3 else "Near Mint"

    return {
        "corners": results,
        "finalGrade": final_grade
    }

# =============================
# API ENDPOINT
# =============================
@app.post("/grade-corner")
def grade_corner_api(request: GradeRequest):
    try:
        front_path = download_image(request.front_image_url)
        back_path = download_image(request.back_image_url)

        result = grade_corners(front_path, back_path)

        return {
            "success": True,
            "card_id": request.card_id,
            **result
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

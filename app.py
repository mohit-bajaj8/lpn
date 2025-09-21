# app.py
import os
import cv2
import numpy as np
from ultralytics import YOLO
import pytesseract

# -------------------------
# CONFIG
# -------------------------
MODEL_PATH = "best.pt"
IMG_FOLDER = "img"
OUTPUT_FOLDER = "output"
CONF_THRESHOLD = 0.4
PADDING = 0.05

# If tesseract is not in PATH, set this (change if needed)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("[INFO] Loading YOLOv8 model...")
model = YOLO(MODEL_PATH)

# -------------------------
# Helpers
# -------------------------
def add_padding(x1, y1, x2, y2, W, H, pad_frac):
    w = x2 - x1
    h = y2 - y1
    pad_w = int(w * pad_frac)
    pad_h = int(h * pad_frac)
    x1p = max(0, x1 - pad_w)
    y1p = max(0, y1 - pad_h)
    x2p = min(W, x2 + pad_w)
    y2p = min(H, y2 + pad_h)
    return x1p, y1p, x2p, y2p

def deskew_image(img):
    """
    Deskew image using minAreaRect on the largest contour of the thresholded image.
    Returns rotated (deskewed) image.
    """
    if img is None or img.size == 0:
        return img

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Use adaptive threshold to handle different lighting
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)

    # Find contours and take the largest one
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img

    # Choose the contour with maximum area (likely the text block / plate region)
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 100:  # tiny area, skip deskew
        return img

    # minAreaRect gives center, (w,h), angle
    rect = cv2.minAreaRect(c)
    (cx, cy), (w, h), angle = rect

    # Adjust angle: cv2's angle is in range [-90, 0)
    if w < h:
        angle = angle + 90

    # If angle is nearly zero, skip rotation
    if abs(angle) < 0.5:
        return img

    # Rotation matrix
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    H, W = img.shape[:2]
    # Compute new bounding dims to avoid cropping
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    newW = int((H * sin) + (W * cos))
    newH = int((H * cos) + (W * sin))

    # Adjust translation
    M[0, 2] += (newW / 2) - cx
    M[1, 2] += (newH / 2) - cy

    rotated = cv2.warpAffine(img, M, (newW, newH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
    return rotated

def preprocess_for_ocr(plate_img):
    # Basic pipeline: grayscale -> upscale -> bilateral filter -> otsu threshold -> morph close
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    # Upscale to help OCR
    scale = 2
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)  # denoise but keep edges
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3,3), np.uint8)
    processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return processed

def ocr_plate(plate_img):
    processed = preprocess_for_ocr(plate_img)
    config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    try:
        text = pytesseract.image_to_string(processed, config=config)
    except pytesseract.pytesseract.TesseractNotFoundError:
        print("[ERROR] Tesseract not found. Install Tesseract or set pytesseract.pytesseract.tesseract_cmd")
        return ""
    return text.strip()

# -------------------------
# Main loop: process images in IMG_FOLDER
# -------------------------
# -------------------------
# Main loop: process images in IMG_FOLDER
# -------------------------
for file_name in os.listdir(IMG_FOLDER):
    if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(IMG_FOLDER, file_name)
    img = cv2.imread(img_path)
    if img is None:
        continue

    H, W = img.shape[:2]
    results = model.predict(source=img, conf=CONF_THRESHOLD, verbose=False)
    res = results[0]
    boxes = res.boxes
    xyxy = boxes.xyxy
    if hasattr(xyxy, "cpu"):
        xyxy = xyxy.cpu().numpy()
    else:
        xyxy = np.array(xyxy)

    if len(xyxy) == 0:
        continue

    base = os.path.splitext(file_name)[0]
    for i, box in enumerate(xyxy):
        x1, y1, x2, y2 = box.astype(int)
        x1p, y1p, x2p, y2p = add_padding(x1, y1, x2, y2, W, H, PADDING)

        # Raw crop
        raw_crop = img[y1p:y2p, x1p:x2p].copy()
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base}_plate_{i}_raw.jpg"), raw_crop)

        # Deskew
        deskewed = deskew_image(raw_crop)
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base}_plate_{i}_deskew.jpg"), deskewed)

        # Preprocess & OCR
        processed = preprocess_for_ocr(deskewed)
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base}_plate_{i}_processed.jpg"), processed)

        text = ocr_plate(deskewed)
        # Cleaned number plate: uppercase alphanumeric only
        import re
        cleaned = "".join(re.findall(r"[A-Z0-9]+", text.upper()))
        
        if cleaned:  # Only print if something detected
            print(cleaned)

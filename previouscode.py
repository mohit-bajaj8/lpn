# # import os
# # import cv2
# # import numpy as np
# # from ultralytics import YOLO

# # # -------------------------
# # # Configuration
# # # -------------------------
# # MODEL_PATH = "best.pt"      # YOLOv8 model
# # IMG_FOLDER = "img"          # input images folder
# # OUTPUT_FOLDER = "output"    # output folder for cropped plates
# # CONF_THRESHOLD = 0.4        # detection confidence
# # PADDING = 0.05              # padding around plate box

# # # -------------------------
# # # Ensure output folder exists
# # # -------------------------
# # os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# # # -------------------------
# # # Load YOLOv8 model
# # # -------------------------
# # print("[INFO] Loading YOLOv8 model...")
# # model = YOLO(MODEL_PATH)

# # # -------------------------
# # # Function to save cropped plate
# # # -------------------------
# # def save_crop(img, bbox, base_name, idx):
# #     x1, y1, x2, y2 = bbox
# #     crop = img[y1:y2, x1:x2]
# #     out_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_plate_{idx}.jpg")
# #     cv2.imwrite(out_path, crop)
# #     print(f"[INFO] Saved cropped plate: {out_path}")
# #     return out_path

# # # -------------------------
# # # Process each image
# # # -------------------------
# # for file_name in os.listdir(IMG_FOLDER):
# #     if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
# #         continue
    
# #     img_path = os.path.join(IMG_FOLDER, file_name)
# #     print(f"[INFO] Processing {img_path}...")
# #     img = cv2.imread(img_path)
# #     if img is None:
# #         print(f"[WARN] Could not read {img_path}")
# #         continue

# #     H, W = img.shape[:2]
# #     results = model.predict(source=img, conf=CONF_THRESHOLD, verbose=False)
# #     res = results[0]
# #     boxes = res.boxes
# #     xyxy = boxes.xyxy
# #     if hasattr(xyxy, "cpu"):
# #         xyxy = xyxy.cpu().numpy()
# #     else:
# #         xyxy = np.array(xyxy)

# #     if len(xyxy) == 0:
# #         print(f"[INFO] No plates detected in {file_name}")
# #         continue

# #     base_name = os.path.splitext(file_name)[0]

# #     for i, box in enumerate(xyxy):
# #         x1, y1, x2, y2 = box.astype(int)

# #         # Add padding
# #         w = x2 - x1
# #         h = y2 - y1
# #         pad_w = int(w * PADDING)
# #         pad_h = int(h * PADDING)
# #         x1p = max(0, x1 - pad_w)
# #         y1p = max(0, y1 - pad_h)
# #         x2p = min(W, x2 + pad_w)
# #         y2p = min(H, y2 + pad_h)

# #         save_crop(img, (x1p, y1p, x2p, y2p), base_name, i)

# # print("[INFO] All done!")


# import os
# import cv2
# import numpy as np
# from ultralytics import YOLO
# import pytesseract
# import pytesseract
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# # -------------------------
# # Configuration
# # -------------------------
# MODEL_PATH = "best.pt"       # YOLOv8 model path
# IMG_FOLDER = "img"           # input images folder
# OUTPUT_FOLDER = "output"     # cropped plates will be saved here
# CONF_THRESHOLD = 0.4         # detection confidence
# PADDING = 0.05               # padding around plate box

# # Path to Tesseract (set this if needed on Windows, e.g., "C:/Program Files/Tesseract-OCR/tesseract.exe")
# # pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# # -------------------------
# # Ensure output folder exists
# # -------------------------
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# # -------------------------
# # Load YOLOv8 model
# # -------------------------
# print("[INFO] Loading YOLOv8 model...")
# model = YOLO(MODEL_PATH)

# # -------------------------
# # Preprocess cropped plate before OCR
# # -------------------------
# def preprocess_plate(plate_img):
#     gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
#     denoised = cv2.bilateralFilter(gray, 11, 17, 17)
#     scale = 2
#     resized = cv2.resize(denoised, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
#     _, thresh = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
#     kernel = np.ones((3,3), np.uint8)
#     processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
#     return processed

# # -------------------------
# # OCR function
# # -------------------------
# def ocr_plate(plate_img):
#     processed = preprocess_plate(plate_img)
#     config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
#     text = pytesseract.image_to_string(processed, config=config)
#     return text.strip()

# # -------------------------
# # Save cropped plate
# # -------------------------
# def save_crop(img, bbox, base_name, idx):
#     x1, y1, x2, y2 = bbox
#     crop = img[y1:y2, x1:x2]
#     out_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_plate_{idx}.jpg")
#     cv2.imwrite(out_path, crop)
#     print(f"[INFO] Saved cropped plate: {out_path}")
#     return crop, out_path

# # -------------------------
# # Process each image
# # -------------------------
# for file_name in os.listdir(IMG_FOLDER):
#     if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
#         continue

#     img_path = os.path.join(IMG_FOLDER, file_name)
#     print(f"\n[INFO] Processing {img_path}...")
#     img = cv2.imread(img_path)
#     if img is None:
#         print(f"[WARN] Could not read {img_path}")
#         continue

#     H, W = img.shape[:2]
#     results = model.predict(source=img, conf=CONF_THRESHOLD, verbose=False)
#     res = results[0]
#     boxes = res.boxes
#     xyxy = boxes.xyxy
#     if hasattr(xyxy, "cpu"):
#         xyxy = xyxy.cpu().numpy()
#     else:
#         xyxy = np.array(xyxy)

#     if len(xyxy) == 0:
#         print(f"[INFO] No plates detected in {file_name}")
#         continue

#     base_name = os.path.splitext(file_name)[0]

#     for i, box in enumerate(xyxy):
#         x1, y1, x2, y2 = box.astype(int)

#         # Add padding
#         w = x2 - x1
#         h = y2 - y1
#         pad_w = int(w * PADDING)
#         pad_h = int(h * PADDING)
#         x1p = max(0, x1 - pad_w)
#         y1p = max(0, y1 - pad_h)
#         x2p = min(W, x2 + pad_w)
#         y2p = min(H, y2 + pad_h)

#         # Save crop
#         crop, out_path = save_crop(img, (x1p, y1p, x2p, y2p), base_name, i)

#         # OCR
#         text = ocr_plate(crop)
#         print(f"[RESULT] Detected Plate Number: {text}")

# print("\n[INFO] All done!")

import cv2
import pytesseract
from ultralytics import YOLO
import os

# Set tesseract path (change if installed elsewhere)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Create output folder if not exists
os.makedirs("output", exist_ok=True)

# Load YOLO model
print("[INFO] Loading YOLOv8 model...")
model = YOLO("best.pt")

# Input image
image_path = "img/v12.jpg"
print(f"[INFO] Processing {image_path}...")
img = cv2.imread(image_path)

# Run detection
results = model.predict(img)

# Loop through detections
for i, r in enumerate(results):
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        plate_crop = img[y1:y2, x1:x2]

        # Save cropped plate
        crop_path = f"output/v1_plate_{i}.jpg"
        cv2.imwrite(crop_path, plate_crop)
        print(f"[INFO] Saved cropped plate: {crop_path}")

        # ---------------- Preprocessing ----------------
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)            # grayscale
        resized = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)  # upscale
        _, thresh = cv2.threshold(resized, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # binarize

        # ---------------- OCR ----------------
        config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        text = pytesseract.image_to_string(thresh, config=config)

        print(f"[RESULT] Plate Text: {text.strip()}")

        # Save the preprocessed plate for reference
        cv2.imwrite(f"output/v1_plate_{i}_processed.jpg", thresh)

print("[INFO] Done.")

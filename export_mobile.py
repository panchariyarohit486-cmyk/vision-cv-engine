"""Export models to on-device (LiteRT / TFLite) format for OFFLINE Android use.

Run this ONCE on your PC (needs internet only to download the base weights). It
produces mobile model files that you drop into your Android/Flutter app's assets.

IMPORTANT: nothing in this file runs inside the APK. This is the one-time
conversion step. The APK ships the .tflite files, not Python/torch.
"""
from ultralytics import YOLO

# --- Object detection: YOLOv8n -> LiteRT/TFLite ---
# As of recent Ultralytics, TFLite export is unified under LiteRT (same .tflite file).
model = YOLO("yolov8n.pt")

# Float export (larger, most accurate):
model.export(format="tflite", imgsz=640)

# Smaller + faster on phones (recommended for APK). INT8 needs calibration images;
# Ultralytics uses a default calibration set automatically:
# model.export(format="tflite", int8=True, imgsz=640)

print("Done. Find the .tflite inside the 'yolov8n_saved_model/' folder.")
print("COCO class labels are the 80 standard names (ship a labels.txt with the app).")

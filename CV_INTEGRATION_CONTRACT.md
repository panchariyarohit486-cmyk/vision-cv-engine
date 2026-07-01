# CV Integration Contract (Offline / On-Device)

This is the handoff from the CV work to whoever builds the app (any framework). It
defines the model files, their exact I/O, and the post-processing the app must do.
The CV models handle detection + depth; **everything below the model is app-side logic
that the CV side specifies here.**

## 1. Files delivered
- `yolov8n_float32.tflite` — object detection (produced by `export_mobile.py`)
- `labels.txt` — the 80 COCO class names, one per line, index-aligned
- (optional later) `midas_small.tflite` — depth estimation

## 2. Detection model I/O
**Input**
- Shape `[1, 640, 640, 3]`, dtype `float32`, layout **NHWC**
- Color **RGB**, pixels normalized to **0..1** (divide by 255)
- Resize the captured frame to 640×640 before feeding (keep original size to scale boxes back)

**Output**
- One tensor `[1, 84, 8400]`. Transpose to `[8400, 84]`.
- Each row: `[cx, cy, w, h, score_0 ... score_79]`
  - `cx, cy, w, h` = box center + size (confirm during verify whether 0..1 normalized or
    0..640 pixel space; scale accordingly to the original image)
  - class = argmax of the 80 scores; confidence = that max score

**App-side post-processing (not in the model)**
1. Filter rows with confidence < 0.35 (tunable).
2. Convert `cx,cy,w,h` → `x,y,w,h` (top-left) and scale to original image pixels.
3. Run **NMS** (IoU 0.45) to remove duplicate boxes.
4. Look up label from `labels.txt` by class index.

Result per object: `{ label, confidence, bbox:[x,y,w,h] }`.

## 3. Distance (choose one)
- **v1 (no model):** proximity from box size — normalize each box area against the frame;
  bigger ⇒ nearer. Bucket into `near / medium / far` with two thresholds. Zero extra model.
- **v2 (MiDaS on-device):** run `midas_small.tflite`, get the depth map, sample the **median
  of the inner 50%** of each box, bucket by percentile. MiDaS output is **relative** (higher =
  nearer), not meters — report zones, not metres.

## 4. Position
Split image width into thirds → `left / center / right` from each box's center-x.

## 5. Scene caption (on-device, template — no model, fully offline)
Build one sentence from the structured results. Rules:
- Count objects per label. `1` → "a laptop"; `>1` → "3 bicycles".
- Join: "a laptop, a mouse and a cup".
- If any object is in the `near` zone, append: "The <nearest> is close by."
- If nothing detected: "No clear objects detected in the scene."

Example: `In the scene there is a laptop, a mouse and a cup. The cup is close by.`
(This mirrors `perception/spatial.py::template_caption` in the Python reference project.)

## 6. Translation + speech (app-side, offline)
- Feed the English caption to **Google ML Kit On-Device Translation** (Hindi/other packs
  downloaded once) → localized text.
- Speak with the platform **TextToSpeech** engine (offline voice data).

## 7. Final object the app builds (for its own UI/TTS)
```json
{
  "objects": [
    { "label": "laptop", "confidence": 0.91, "bbox": [430,150,180,120],
      "position": "center", "distance_zone": "near" }
  ],
  "caption_en": "In the scene there is a laptop. The laptop is close by.",
  "caption_local": "<ML Kit translation>"
}
```

## 8. Parity check (CV side owns this)
Run `verify_tflite.py` on several images and confirm the `.tflite` detections match the
torch YOLOv8n results from the reference project. Hand over only after parity is confirmed.

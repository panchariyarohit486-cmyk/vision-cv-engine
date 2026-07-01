# Running Fully Offline Inside an APK

## The one thing to understand first
The current project is a **server**: Python + torch run YOLOv8n, MiDaS, BLIP and Marian,
and the phone uploads an image to it. **None of that Python can go inside an APK.** torch +
transformers do not run natively on Android, and shipping Python-in-Android (Chaquopy/Termux)
with torch is not practical.

Going offline means a different design: each model runs **on the phone** in a mobile runtime
(LiteRT / ONNX Runtime Mobile), so the models must be **converted** to a mobile format first.
The Python project stays useful as your reference/prototype and as the tool that *exports* the
mobile models — but the APK re-implements inference natively.

```
BEFORE (server):  phone --image--> Flask + torch (YOLO/MiDaS/BLIP/Marian) --JSON--> phone
AFTER  (offline): phone runs YOLO.tflite + MiDaS.tflite + caption + ML Kit + TTS, no network
```

## Offline stack — component by component

| Task | Server (now) | Offline on-device | Difficulty |
|------|--------------|-------------------|------------|
| Object detection | YOLOv8n (torch) | **YOLOv8n → LiteRT/TFLite** (or ONNX) | Easy — well supported |
| Distance | MiDaS (torch) | **MiDaS-small → TFLite/ONNX**, or a bbox-size heuristic for v1 | Medium |
| Scene caption | BLIP (torch) | **Template from detections** (v1), or a tiny on-device VLM (advanced) | Template=easy, VLM=hard |
| Multilingual | MarianMT (torch) | **Google ML Kit on-device translation** (offline language packs) | Easy — built for this |
| Speak it out | (frontend) | **Android TextToSpeech** (offline voice data) | Easy — built in |

### 1. Detection — the solid part
Export once on your PC:
```bash
python export_mobile.py          # writes yolov8n_saved_model/yolov8n_float32.tflite
```
Drop the `.tflite` + a `labels.txt` (80 COCO names) into the app's assets. Run it with the
LiteRT interpreter (native Android) or the official Flutter plugin.

### 2. Distance
Two options:
- **Proper:** convert MiDaS-small to TFLite/ONNX (via `torch.onnx.export` → onnx2tf, or use a
  pre-converted MiDaS-small tflite that already exists publicly), run it on-device, sample the
  depth map inside each box (same near/medium/far logic as the server `fusion.py`).
- **v1 shortcut (no depth model):** approximate proximity from **bounding-box size** — a bigger
  box usually means the object is closer. Crude but zero extra model, good enough to ship a first
  offline version, upgrade to MiDaS later.

### 3. Scene caption — the hard part, be realistic
A full captioning transformer (BLIP) on-device is heavy and slow. Two honest routes:
- **v1 (recommended): template caption on-device.** Build the sentence from the detected objects
  + counts + positions + proximity — exactly like `spatial.template_caption()` in this project,
  reimplemented in Kotlin/Dart. Runs instantly, no extra model, fully offline. It won't be as
  fluent as BLIP but it is reliable and factual.
- **v2 (advanced): a tiny on-device VLM.** Small VLMs now exist (e.g. SmolVLM-256M/500M,
  Moondream-0.5B with int8/int4). These can run on phones with ~2GB RAM but need a runtime like
  llama.cpp/MediaPipe LLM and autoregressive decoding is slow on a phone CPU. Only attempt this
  after v1 works.

### 4. Multilingual — use ML Kit
Don't ship Marian in the app. Use **Google ML Kit On-Device Translation**: it downloads small
language packs (Hindi, etc.) once, then translates fully offline. Feed it your English template
caption → get the target language out.

### 5. Speaking — Android TextToSpeech
Use the built-in `TextToSpeech` engine. It works offline once the language's voice data is
downloaded on the device.

## Which app framework?
- **Flutter (fastest path):** the official `ultralytics_yolo` plugin runs YOLO on-device (LiteRT
  on Android) with a drop-in `.tflite`; `google_mlkit_translation` and `flutter_tts` cover
  translation + speech. Least native code.
- **Native Android (Kotlin):** most examples/control. Use the LiteRT `Interpreter` for YOLO,
  ML Kit Translation, and `TextToSpeech`. More boilerplate but very well documented.

## Recommended phased plan (don't build it all at once)
1. **v0:** Flutter/Android app that runs `yolov8n.tflite` on a captured photo and draws boxes. Offline.
2. **v1:** add bbox-size proximity + a template caption in the app + ML Kit translation + TTS.
   This is already a complete, fully-offline assistive app.
3. **v2:** replace bbox-heuristic with on-device MiDaS depth.
4. **v3 (optional):** swap the template caption for a tiny on-device VLM if you want richer captions.

## Realistic expectations
- APK size grows by the model sizes you bundle (YOLOv8n tflite ~6–12 MB; MiDaS-small tens of MB;
  a VLM would add hundreds of MB).
- Detection is fast on modern phones. Depth is heavier. A VLM caption is the slowest by far.
- Everything above runs with **no internet and no API keys** once the on-device models/packs are
  present.

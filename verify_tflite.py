"""Verify the exported YOLOv8n .tflite gives sensible detections.

Run this on your PC AFTER export_mobile.py. It proves the on-device model works,
and shows the app team EXACTLY how the raw output tensor must be decoded (this same
decoding must be re-implemented in the app, since it is NOT inside the model).

    python verify_tflite.py yolov8n_saved_model/yolov8n_float32.tflite image.jpg
"""
import sys
import numpy as np
import cv2

try:
    from ai_edge_litert.interpreter import Interpreter   # new LiteRT package
except Exception:
    from tensorflow.lite.python.interpreter import Interpreter  # fallback

COCO = ['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat',
'traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog',
'horse','sheep','cow','elephant','bear','zebra','giraffe','backpack','umbrella','handbag',
'tie','suitcase','frisbee','skis','snowboard','sports ball','kite','baseball bat',
'baseball glove','skateboard','surfboard','tennis racket','bottle','wine glass','cup',
'fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli','carrot',
'hot dog','pizza','donut','cake','chair','couch','potted plant','bed','dining table',
'toilet','tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven',
'toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear','hair drier',
'toothbrush']

MODEL, IMG = sys.argv[1], sys.argv[2]
CONF, IOU = 0.35, 0.45

itp = Interpreter(model_path=MODEL); itp.allocate_tensors()
inp, out = itp.get_input_details()[0], itp.get_output_details()[0]
_, H, W, _ = inp["shape"]                 # tflite is NHWC, e.g. [1,640,640,3]
print("input:", inp["shape"], inp["dtype"], "| output:", out["shape"])

# --- preprocess: resize to model size, RGB, 0-1 float, NHWC ---
orig = cv2.imread(IMG); oh, ow = orig.shape[:2]
img = cv2.cvtColor(cv2.resize(orig, (W, H)), cv2.COLOR_BGR2RGB).astype("float32") / 255.0
itp.set_tensor(inp["index"], img[None]); itp.invoke()
pred = itp.get_tensor(out["index"])[0]    # shape [84, 8400]  (4 box + 80 classes)

pred = pred.T                             # -> [8400, 84]
boxes_raw, scores_raw = pred[:, :4], pred[:, 4:]
cls_ids = scores_raw.argmax(1)
confs = scores_raw.max(1)
keep = confs > CONF
boxes_raw, cls_ids, confs = boxes_raw[keep], cls_ids[keep], confs[keep]

# NOTE: ultralytics tflite boxes are cx,cy,w,h. Check whether they are normalized
# (0-1) or in model-pixel (0-640) space, then scale to the ORIGINAL image.
scale = 1.0 if boxes_raw.max() > 1.5 else W    # heuristic: >1.5 means already pixels
cx, cy, w, h = (boxes_raw * (1 if scale == 1.0 else 1)).T
cx, cy, w, h = cx * (ow / W if scale == 1.0 else ow / W), cy * (oh / H), w * (ow / W), h * (oh / H)
x1, y1 = cx - w / 2, cy - h / 2
xywh = np.stack([x1, y1, w, h], 1)

idxs = cv2.dnn.NMSBoxes(xywh.tolist(), confs.tolist(), CONF, IOU)
print(f"\n{len(idxs)} objects:")
for i in np.array(idxs).flatten():
    b = xywh[i].astype(int)
    print(f"  {COCO[cls_ids[i]]:<12} conf={confs[i]:.2f}  bbox(x,y,w,h)={b.tolist()}")

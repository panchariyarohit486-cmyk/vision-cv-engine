"""FULL offline output: detection + distance zone + position + scene caption.

    python verify_full.py yolov8n.onnx midas_small.onnx test_01.jpg

No caption model needed — the caption is built on-device from the detected objects
(counts + nearest object). This mirrors the logic the app implements natively.
Translation to other languages is done app-side (ML Kit), not here.
"""
import sys
from collections import Counter
import numpy as np
import cv2
import onnxruntime as ort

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

DET, DEPTH, IMG = sys.argv[1], sys.argv[2], sys.argv[3]
CONF, IOU = 0.35, 0.45

orig = cv2.imread(IMG)
oh, ow = orig.shape[:2]

# ---------- Detection ----------
det = ort.InferenceSession(DET, providers=["CPUExecutionProvider"])
di = det.get_inputs()[0]
_, _, H, W = di.shape
x = cv2.cvtColor(cv2.resize(orig, (W, H)), cv2.COLOR_BGR2RGB).astype("float32") / 255.0
x = np.transpose(x, (2, 0, 1))[None]
p = det.run(None, {di.name: x})[0][0].T
boxes, scores = p[:, :4], p[:, 4:]
cls = scores.argmax(1); conf = scores.max(1)
k = conf > CONF
boxes, cls, conf = boxes[k], cls[k], conf[k]
cx, cy, w, h = boxes.T
if boxes.max() <= 1.5:
    cx, cy, w, h = cx * ow, cy * oh, w * ow, h * oh
else:
    cx, cy, w, h = cx * ow / W, cy * oh / H, w * ow / W, h * oh / H
xywh = np.stack([cx - w / 2, cy - h / 2, w, h], 1)
idxs = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), conf.tolist(), CONF, IOU)).flatten()

# ---------- Depth ----------
dep = ort.InferenceSession(DEPTH, providers=["CPUExecutionProvider"])
dname = dep.get_inputs()[0].name
mean = np.array([0.485, 0.456, 0.406], dtype="float32")
std  = np.array([0.229, 0.224, 0.225], dtype="float32")
m = cv2.cvtColor(cv2.resize(orig, (256, 256)), cv2.COLOR_BGR2RGB).astype("float32") / 255.0
m = np.transpose((m - mean) / std, (2, 0, 1))[None]
depth = np.squeeze(dep.run(None, {dname: m})[0])
depth = cv2.resize(depth, (ow, oh))
near_t = np.quantile(depth, 0.66)
far_t  = np.quantile(depth, 0.33)

def zone_of(box):
    x0, y0, bw, bh = box
    ccx, ccy = x0 + bw / 2, y0 + bh / 2
    x1, y1 = int(ccx - bw * 0.25), int(ccy - bh * 0.25)
    x2, y2 = int(ccx + bw * 0.25), int(ccy + bh * 0.25)
    patch = depth[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    v = float(np.median(patch)) if patch.size else float(np.median(depth))
    return "near" if v >= near_t else "far" if v <= far_t else "medium"

def position_of(box):
    ccx = box[0] + box[2] / 2
    if ccx < ow / 3:      return "left"
    if ccx > 2 * ow / 3:  return "right"
    return "center"

# ---------- Build structured objects ----------
objects = []
for i in idxs:
    b = xywh[i].astype(int).tolist()
    objects.append({
        "label": COCO[cls[i]],
        "confidence": round(float(conf[i]), 2),
        "bbox": b,
        "position": position_of(b),
        "zone": zone_of(b),
    })

# ---------- Scene caption (on-device template, no model) ----------
def build_caption(objs):
    if not objs:
        return "No clear objects detected in the scene."
    counts = Counter(o["label"] for o in objs)
    def phrase(lbl, n):
        return f"{n} {lbl}s" if n > 1 else f"a {lbl}"
    parts = [phrase(l, n) for l, n in counts.items()]
    body = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    near = [o["label"] for o in objs if o["zone"] == "near"]
    tail = f" The {near[0]} is close by." if near else ""
    return f"The scene contains {body}.{tail}"

caption = build_caption(objects)

# ---------- Print ----------
print(f"{len(objects)} objects:")
for o in objects:
    print(f"  {o['label']:<12} conf={o['confidence']}  zone={o['zone']:<6} pos={o['position']:<6} bbox={o['bbox']}")
print("\nCAPTION:", caption)
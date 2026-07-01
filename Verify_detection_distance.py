"""Full offline output: object detection + distance zone (near/medium/far).

    python verify_detection_distance.py yolov8n.onnx midas_small.onnx test_01.jpg

Detection: YOLOv8n ONNX. Depth: MiDaS-small ONNX. For each detected object we sample
the depth map inside the inner half of its box and bucket it into near/medium/far.
MiDaS gives RELATIVE depth (higher = nearer), so we report zones, not metres.
"""
import sys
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

# ---------- Detection (YOLOv8n) ----------
det = ort.InferenceSession(DET, providers=["CPUExecutionProvider"])
di = det.get_inputs()[0]
_, _, H, W = di.shape
x = cv2.cvtColor(cv2.resize(orig, (W, H)), cv2.COLOR_BGR2RGB).astype("float32") / 255.0
x = np.transpose(x, (2, 0, 1))[None]
p = det.run(None, {di.name: x})[0][0].T          # [8400, 84]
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

# ---------- Depth (MiDaS) ----------
dep = ort.InferenceSession(DEPTH, providers=["CPUExecutionProvider"])
dname = dep.get_inputs()[0].name
mean = np.array([0.485, 0.456, 0.406], dtype="float32")
std  = np.array([0.229, 0.224, 0.225], dtype="float32")
m = cv2.cvtColor(cv2.resize(orig, (256, 256)), cv2.COLOR_BGR2RGB).astype("float32") / 255.0
m = ((m - mean) / std)
m = np.transpose(m, (2, 0, 1))[None]
depth = np.squeeze(dep.run(None, {dname: m})[0])     # [256,256] relative inverse-depth
depth = cv2.resize(depth, (ow, oh))                  # align with original image / boxes

near_t = np.quantile(depth, 0.66)                    # higher MiDaS value = nearer
far_t  = np.quantile(depth, 0.33)

def zone_of(box):
    x0, y0, bw, bh = box
    ccx, ccy = x0 + bw / 2, y0 + bh / 2
    x1, y1 = int(ccx - bw * 0.25), int(ccy - bh * 0.25)   # inner 50% of the box
    x2, y2 = int(ccx + bw * 0.25), int(ccy + bh * 0.25)
    patch = depth[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    v = float(np.median(patch)) if patch.size else float(np.median(depth))
    return "near" if v >= near_t else "far" if v <= far_t else "medium"

print(f"{len(idxs)} objects:")
for i in idxs:
    b = xywh[i].astype(int).tolist()
    print(f"  {COCO[cls[i]]:<12} conf={conf[i]:.2f}  zone={zone_of(b):<6} bbox={b}")
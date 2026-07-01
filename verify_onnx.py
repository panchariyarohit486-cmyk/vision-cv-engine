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

MODEL, IMG = sys.argv[1], sys.argv[2]
CONF, IOU = 0.35, 0.45

sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
_, _, H, W = inp.shape
print("input:", inp.shape, "| output:", sess.get_outputs()[0].shape)

orig = cv2.imread(IMG)
oh, ow = orig.shape[:2]
img = cv2.cvtColor(cv2.resize(orig, (W, H)), cv2.COLOR_BGR2RGB).astype("float32") / 255.0
img = np.transpose(img, (2, 0, 1))[None]

pred = sess.run(None, {inp.name: img})[0][0]
pred = pred.T

boxes, scores = pred[:, :4], pred[:, 4:]
cls_ids = scores.argmax(1)
confs = scores.max(1)
keep = confs > CONF
boxes, cls_ids, confs = boxes[keep], cls_ids[keep], confs[keep]

cx, cy, w, h = boxes.T
if boxes.max() <= 1.5:                      # boxes normalized 0-1 -> full image size se scale
    cx, cy, w, h = cx * ow, cy * oh, w * ow, h * oh
else:                                       # pixel space (0-640) -> ratio se scale
    cx, cy, w, h = cx * ow / W, cy * oh / H, w * ow / W, h * oh / H
xywh = np.stack([cx - w / 2, cy - h / 2, w, h], 1)

idxs = cv2.dnn.NMSBoxes(xywh.tolist(), confs.tolist(), CONF, IOU)
print(f"\n{len(idxs)} objects:")
for i in np.array(idxs).flatten():
    b = xywh[i].astype(int)
    print(f"  {COCO[cls_ids[i]]:<12} conf={confs[i]:.2f}  bbox(x,y,w,h)={b.tolist()}")
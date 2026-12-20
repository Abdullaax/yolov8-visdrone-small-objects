"""Run a model over the test split and cache predictions (resumable). usage: python predict_test.py baseline|finetuned
Uses the same inference recipe as the Ultralytics validator (rect letterbox, conf 0.001, IoU 0.7, multi-label NMS)."""
import sys, os, glob, pickle, time, cv2, numpy as np, torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops, nms
torch.set_num_threads(1)
tag = sys.argv[1]
W = {'baseline': 'yolov8n.pt', 'finetuned': 'runs/finetune/weights/best.pt'}[tag]
COCO2VD = {0: 0, 1: 2, 2: 3, 3: 9, 5: 8, 7: 5}     # COCO id -> VisDrone id (baseline only)
out = f'preds_{tag}.pkl'
res = pickle.load(open(out, 'rb')) if os.path.exists(out) else {}
net = YOLO(W).model.float().eval(); nc = len(net.names)
files = sorted(glob.glob('/home/claude/ds/test/images/*.jpg'))
t0 = time.time(); n = 0
for p in files:
    k = os.path.basename(p)
    if k in res: continue
    im0 = cv2.imread(p); lb = LetterBox((640, 640), auto=True, stride=32)(image=im0)
    x = torch.from_numpy(np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)))[None].float() / 255
    with torch.no_grad(): y = net(x)
    d = nms.non_max_suppression(y[0] if isinstance(y, (list, tuple)) else y, 0.001, 0.7, multi_label=True, max_det=400, nc=nc)[0]
    d[:, :4] = ops.scale_boxes(x.shape[2:], d[:, :4], im0.shape)
    xyxy, conf, cls = d[:, :4].numpy(), d[:, 4].numpy(), d[:, 5].numpy().astype(int)
    if tag == 'baseline':
        keep = np.array([c in COCO2VD for c in cls], bool)
        xyxy, conf, cls = xyxy[keep], conf[keep], np.array([COCO2VD[c] for c in cls[keep]], int)
    res[k] = (xyxy.astype(np.float32), conf.astype(np.float32), cls, im0.shape[:2]); n += 1
    if time.time() - t0 > 270: break
pickle.dump(res, open(out, 'wb'))
print(tag, 'cached', len(res), 'of', len(files), 'this call', n)

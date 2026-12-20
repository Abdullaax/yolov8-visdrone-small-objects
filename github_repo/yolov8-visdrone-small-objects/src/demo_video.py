"""Run the fine-tuned model frame by frame on a stream of test images and record the annotated output with live FPS.
(For a real webcam use demo_webcam.py.)"""
import cv2, glob, time, sys, numpy as np, torch
from ultralytics import YOLO
torch.set_num_threads(1)
W = sys.argv[1] if len(sys.argv) > 1 else 'runs/finetune/weights/best.pt'
m = YOLO(W); files = sorted(glob.glob('/home/claude/ds/test/images/*.jpg'))[400:580]   # 180 frames played at 10 fps = 18 s
vw = cv2.VideoWriter('out/demo_fine_tuned.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480)); fps = 0; t_prev = time.time()
for f in files:
    im = cv2.imread(f); r = m.predict(im, imgsz=640, conf=0.25, iou=0.7, device='cpu', verbose=False)[0]
    out = r.plot(line_width=1, font_size=8)
    now = time.time(); inst = 1 / (now - t_prev); t_prev = now; fps = inst if fps == 0 else .9 * fps + .1 * inst
    h, w = out.shape[:2]; canvas = np.full((480, 640, 3), 255, np.uint8); canvas[:h, :w] = out
    cv2.rectangle(canvas, (0, 0), (250, 26), (0, 0, 0), -1)
    cv2.putText(canvas, f'FPS {fps:4.1f} | objects {len(r.boxes)}', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 1, cv2.LINE_AA); vw.write(canvas)
vw.release(); print('frames', len(files), 'final FPS', round(fps, 1))

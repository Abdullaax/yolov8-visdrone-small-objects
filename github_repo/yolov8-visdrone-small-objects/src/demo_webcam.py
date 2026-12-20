"""Live webcam demo. Press q to quit. Record the screen with any recorder (15-20 s) for the submission.
usage: python demo_webcam.py best.pt"""
import cv2, sys, time
from ultralytics import YOLO
m = YOLO(sys.argv[1] if len(sys.argv) > 1 else 'best.pt'); cap = cv2.VideoCapture(0); fps = 0; t0 = time.time()
while cap.isOpened():
    ok, frame = cap.read()
    if not ok: break
    r = m.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]; out = r.plot()
    now = time.time(); inst = 1 / (now - t0); t0 = now; fps = inst if fps == 0 else .9 * fps + .1 * inst
    cv2.putText(out, f'FPS {fps:.1f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('YOLOv8n fine-tuned (VisDrone)', out)
    if cv2.waitKey(1) & 0xFF == ord('q'): break
cap.release(); cv2.destroyAllWindows()

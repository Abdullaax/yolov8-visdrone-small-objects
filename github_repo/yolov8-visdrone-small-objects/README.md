# Small object detection with YOLOv8n: baseline vs fine-tuned (VisDrone2019-DET)

AI 375 Computer Vision, Assignment 2. Compares the pretrained `yolov8n.pt` (COCO) with the same network fine-tuned on VisDrone.

## Test-set results (1,610 test-dev images, imgsz 640)

| Metric | Baseline | Fine-tuned |
|---|---|---|
| mAP@0.5 (10 classes) | 0.034 | 0.104 |
| mAP@0.5:0.95 (10 classes) | 0.018 | 0.056 |
| Precision / Recall (10 classes) | 0.122 / 0.046 | 0.284 / 0.144 |
| mAP@0.5 (6 classes the baseline can predict) | 0.056 | 0.152 |
| Total time per image (CPU, 1 thread) | 86.7 ms (11.5 FPS) | 69.5 ms (14.4 FPS) |

![comparison](results/performance_comparison.png)

## Contents
- `best.pt` fine-tuned weights, `demo.mp4` demo, `Technical_Report.docx` report
- `src/` all scripts, `training/` exact training args and per-epoch results, `results/` metrics, figures and sample detections
- `README.txt` full details: dataset splits, preprocessing, environment, seed, reproduction steps and limitations

## Quick use
```bash
pip install -r requirements.txt
python src/demo_webcam.py best.pt
```
Splits: 5,100 of 6,471 train images (CPU time limit), 548 validation (60 monitored), 1,610 test. See `README.txt`.

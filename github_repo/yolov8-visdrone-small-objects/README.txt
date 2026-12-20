Small Object Detection Using YOLOv8: baseline vs fine-tuned (VisDrone2019-DET)
==============================================================================

CONTENTS
  Technical_Report.docx   4-6 page report (5 pages)
  best.pt                 fine-tuned YOLOv8n weights (epoch 15 of 15)
  demo.mp4                18 s demo, fine-tuned model run frame by frame on a stream of test images, FPS on screen
  training/               args.yaml (exact training arguments), results.csv (per-epoch losses/metrics), visdrone2.yaml
  results/                metrics.json (all test metrics), speed.json, figures (png), 5 sample detection rows (sample_*.jpg)
  src/                    all scripts (see "How to reproduce")

DATASET
  VisDrone2019-DET, 10 classes (pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor).
  Labels are in YOLO format (Kaggle "banuprasadb/visdrone-dataset" version).
  Split sizes:
    train       6,471 images   -> 5,100 used (15 epochs x 340 different images, shuffled with seed 0; each image seen once)
    validation    548 images   -> 60 fixed images (src/val_monitor_files.txt) scored after every epoch to pick best.pt
    test-dev    1,610 images   -> final evaluation only (75,102 objects). Never used for training or model selection.
  The training subset is smaller than the full training set because training ran on one CPU core with a 5-minute limit per command.

PREPROCESSING
  Every image was resized so its longer side is 640 px (cv2.INTER_AREA); normalised YOLO labels are unchanged.
  Both models use imgsz=640. No other preprocessing.

MODELS
  Baseline   : yolov8n.pt (COCO), no changes. COCO classes mapped to VisDrone: person->pedestrian, bicycle->bicycle, car->car,
               motorcycle->motor, bus->bus, truck->truck. people/van/tricycle/awning-tricycle cannot be predicted by the baseline.
               Metrics are therefore reported for all 10 classes and for the 6 mappable classes.
  Fine-tuned : yolov8n, initialised from yolov8n.pt. epochs 15, batch 8, imgsz 640, AdamW, lr0 0.001, lrf 0.1 (linear decay to 1e-4),
               momentum 0.937, weight decay 5e-4, warmup 1 epoch, close_mosaic 3, default Ultralytics augmentation, seed 0, CPU.

EVALUATION
  Same 1,610 test images for both models; inference conf 0.001, NMS IoU 0.7, multi-label NMS, max 400 detections.
  Own evaluator (src/evaluate.py) built on ultralytics.utils.metrics.ap_per_class; cross-checked against ultralytics val on a
  300-image test subset (mAP50 0.1079 vs 0.1077, mAP50-95 0.0605 vs 0.0601).
  Speed: batch 1, one CPU thread, conf 0.25, mean over 79 test images (after one warm-up), preprocess + inference + postprocess.

ENVIRONMENT
  Linux (Ubuntu 24), 1 CPU core, 4 GB RAM, no GPU. Python 3.12.3, ultralytics 8.4.250, torch 2.16.0 (CPU use), OpenCV, NumPy,
  Pillow, matplotlib (see requirements.txt). Random seed: 0 (training, chunk shuffling, monitor sample).
  Training was not bit-for-bit deterministic (deterministic=False), so a re-run may differ slightly.

HOW TO REPRODUCE  (edit the paths at the top of each script; they point to /home/claude/...)
  1. python src/prep.py          # resizes val and test-dev images to 640 into ds/ (originals from the VisDrone zips)
  2. python src/prep2.py         # streams the 6,471 train images out of the inner images.zip, resizes, pairs with labels
  3. python src/setup_splits.py  # builds ds2/val (548) and ds2/val_monitor (60)
  4. python src/train_chunk.py   # run repeatedly until it prints FINISHED (one epoch per call; needs visdrone2.yaml in the same folder)
  5. python src/predict_test.py baseline ; python src/predict_test.py finetuned
  6. python src/evaluate.py      # writes metrics.json
  7. python src/make_figures.py  # figures and 5 sample rows;  python src/demo_video.py  # demo video
  Live webcam demo: python src/demo_webcam.py best.pt   (press q to quit)

NOTES AND LIMITATIONS
  - Single training run, single seed; no confidence intervals.
  - A first pilot trained on 438 validation images (before the training images were available) was discarded; no pilot numbers are reported.
  - demo.mp4 is a recording of the model processing a stream of test images, not a webcam capture.
  - GitHub repository link: (this repository)

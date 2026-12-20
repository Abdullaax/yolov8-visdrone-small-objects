# Small Object Detection with YOLOv8n: Baseline vs Fine-Tuned (VisDrone2019-DET)

**AI 375 – Computer Vision | Assignment 2**

## Project Overview

This project evaluates whether fine-tuning improves YOLOv8 performance on small objects in drone images. The pretrained `yolov8n.pt` (COCO weights) is compared with the same architecture fine-tuned on the VisDrone2019-DET dataset.

Both models are evaluated on the same 1,610 test images at an input size of 640 pixels.

### Student Information

| Field | Details |
|---|---|
| **Name** | Muhammad Abdullah Awan |
| **Roll Number** | F2023376238 |
| **Subject** | Computer Vision |
| **Course Code** | AI 375 |
| **Section** | A2 |
| **Assignment** | Assignment 2 |

## Project Deliverables

- **Technical Report:** `Technical_Report.docx`
- **Fine-Tuned Model Weights:** `best.pt`
- **Demo Video:** `demo.mp4`

## Results

**Test-dev evaluation:** 1,610 images containing 75,102 objects.

| Metric | Baseline | Fine-Tuned |
|---|---:|---:|
| Precision (10 classes) | 0.122 | 0.284 |
| Recall (10 classes) | 0.046 | 0.144 |
| mAP@0.5 (10 classes) | 0.034 | 0.104 |
| mAP@0.5:0.95 (10 classes) | 0.018 | 0.056 |
| mAP@0.5 (6 shared classes) | 0.056 | 0.152 |
| mAP@0.5:0.95 (6 shared classes) | 0.031 | 0.082 |
| Inference Only (ms, CPU, 1 Thread) | 69.1 | 66.4 |
| Total Per Image (ms) | 86.7 | 69.5 |
| FPS | 11.5 | 14.4 |

The COCO pretrained model does not contain dedicated classes for people, van, tricycle, and awning-tricycle. Therefore, results are reported for both all 10 VisDrone classes and the 6 classes that the baseline model can predict:

- Pedestrian
- Bicycle
- Car
- Truck
- Bus
- Motor

## Recall by Object Size

Recall at confidence threshold 0.25, evaluated on the 6 shared classes:

| Object Size | Baseline | Fine-Tuned |
|---|---:|---:|
| Tiny (under 16 px) | 0.1% | 2.2% |
| Small (16–32 px) | 2.5% | 22.2% |
| Medium (32–96 px) | 17.2% | 47.2% |
| Large (96 px and above) | 33.9% | 49.1% |

Fine-tuning significantly improves detection performance, particularly for small and medium-sized objects. However, tiny objects and crowded scenes remain challenging.

The fine-tuned model also produces more false detections per image at confidence 0.25:

- Baseline: 1.6 false detections per image.
- Fine-Tuned: 6.9 false detections per image.

The technical report discusses these results and limitations in detail.

## Visual Results

### Performance Comparison
[View Performance Comparison](results/performance_comparison.png)

### Training Loss Curves
[View Loss Curves](results/loss_curves.png)

### Recall by Object Size
[View Recall by Object Size](results/recall_by_size.png)

### Sample Detection Results

Each sample compares ground truth, baseline predictions, and fine-tuned predictions from left to right.

- [Sample 1](results/sample_1.jpg)
- [Sample 2](results/sample_2.jpg)
- [Sample 3](results/sample_3.jpg)
- [Sample 4](results/sample_4.jpg)
- [Sample 5](results/sample_5.jpg)

## Dataset and Splits

The project uses the **VisDrone2019-DET** dataset, containing 10 object classes:

1. Pedestrian
2. People
3. Bicycle
4. Car
5. Van
6. Truck
7. Tricycle
8. Awning-Tricycle
9. Bus
10. Motor

Labels are provided in YOLO format using the Kaggle dataset:

`banuprasadb/visdrone-dataset`

### Dataset Distribution

| Split | Images | Usage |
|---|---:|---|
| Training | 6,471 | 5,100 images used for training |
| Validation | 548 | 60 fixed images monitored every epoch |
| Test-dev | 1,610 | Final evaluation only |

**Training details:**

- 5,100 training images were used.
- Training ran for 15 epochs.
- Each epoch used a different shuffled 340-image chunk.
- Random seed: 0.
- The 60-image validation monitoring set was used to select `best.pt`.
- Test-dev images were never used for training or model selection.

Only 5,100 training images were used because training was performed on a single CPU core with a five-minute execution limit per command.

### Preprocessing

Every image is resized so that its longer side is 640 pixels using OpenCV's `INTER_AREA` interpolation method.

The normalized YOLO labels remain unchanged during preprocessing.

## Training Configuration

| Parameter | Configuration |
|---|---|
| Model | YOLOv8n |
| Initial Weights | `yolov8n.pt` |
| Epochs | 15 |
| Batch Size | 8 |
| Image Size | 640 |
| Optimizer | AdamW |
| Momentum | 0.937 |
| Weight Decay | 0.0005 |
| Initial Learning Rate | 0.001 |
| Final Learning Rate | 0.0001 |
| Warm-up | 1 epoch |
| Augmentation | Ultralytics defaults |
| Mosaic | Disabled for the last 3 epochs |
| Random Seed | 0 |
| Hardware | CPU, 1 thread |

The exact training arguments are available in `training/args.yaml`.

Per-epoch training losses and evaluation metrics are available in `training/results.csv`.

## Repository Structure

```text
.
├── README.md
├── README.txt
├── Technical_Report.docx
├── best.pt
├── demo.mp4
├── requirements.txt
│
├── src/
│   ├── prep.py
│   ├── prep2.py
│   ├── setup_splits.py
│   ├── train_chunk.py
│   ├── predict_test.py
│   ├── evaluate.py
│   ├── make_figures.py
│   ├── demo_video.py
│   └── demo_webcam.py
│
├── training/
│   ├── args.yaml
│   └── results.csv
│
└── results/
    ├── performance_comparison.png
    ├── loss_curves.png
    ├── recall_by_size.png
    ├── sample_1.jpg
    ├── sample_2.jpg
    ├── sample_3.jpg
    ├── sample_4.jpg
    └── sample_5.jpg
```

## Environment and Dependencies

The project was developed and executed in the following environment:

| Component | Version / Configuration |
|---|---|
| Operating System | Ubuntu 24 |
| Python | 3.12.3 |
| Ultralytics | 8.4.250 |
| PyTorch | 2.16.0 |
| Hardware | 1 CPU Core |
| RAM | 4 GB |
| GPU | Not Available |

Additional libraries include:

- OpenCV
- NumPy
- Pillow
- Matplotlib

### Installation

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

## How to Reproduce the Project

Before running the scripts, update the hardcoded paths (`/home/claude/...`) at the beginning of the relevant Python files to match your local directory structure.

Follow these steps:

**1. Prepare validation and test images**

```bash
python src/prep.py
```

Resizes the validation and test images to 640 pixels.

**2. Prepare training images**

```bash
python src/prep2.py
```

Extracts and resizes the 6,471 training images and pairs them with their corresponding labels.

**3. Set up dataset splits**

```bash
python src/setup_splits.py
```

Builds the 548-image validation set and the 60-image monitoring set.

**4. Train the model**

```bash
python src/train_chunk.py
```

Trains one epoch per execution. Repeat until the script prints `FINISHED`.

**5. Generate baseline predictions**

```bash
python src/predict_test.py baseline
```

**6. Generate fine-tuned predictions**

```bash
python src/predict_test.py finetuned
```

**7. Evaluate both models**

```bash
python src/evaluate.py
```

Generates the evaluation metrics. The custom evaluator was also checked against the Ultralytics validator on a 300-image test subset:

- Custom evaluator mAP@0.5: 0.1079
- Ultralytics validator mAP@0.5: 0.1077

**8. Generate graphs and sample detections**

```bash
python src/make_figures.py
```

**9. Generate the demo video**

```bash
python src/demo_video.py
```

### Live Webcam Demo

To run the fine-tuned model on a webcam:

```bash
python src/demo_webcam.py best.pt
```

Press `q` to quit the webcam window.

## Limitations

The project has several limitations that should be considered when interpreting the results:

1. **Limited Training:** Only 15 short epochs were completed using 5,100 training images. The validation score was still increasing, indicating that additional training might improve performance.

2. **Single Training Run:** Only one training run with one random seed was performed. Therefore, confidence intervals could not be calculated, and training was not completely deterministic.

3. **Small Validation Monitoring Set:** Only 60 validation images were monitored during training, which makes best-epoch selection potentially noisy.

4. **Baseline Class Mapping:** The baseline model uses an approximate mapping between COCO and VisDrone classes.

5. **Hardware Limitations:** All inference timings were measured using a single CPU thread rather than a GPU.

6. **False Detections:** The fine-tuned model achieves higher recall but also produces more false detections per image.

7. **Tiny Object Detection:** Detecting extremely small objects and objects in crowded scenes remains challenging.

8. **Demo Video:** The `demo.mp4` file demonstrates the model running on a stream of test images rather than an actual webcam recording.

## Conclusion

This project demonstrates that fine-tuning YOLOv8n on the VisDrone2019-DET dataset improves its ability to detect objects in drone imagery compared with the pretrained COCO model.

The fine-tuned model achieves improvements in precision, recall, mAP@0.5, and mAP@0.5:0.95. The largest improvements are observed in small and medium-sized object detection.

Although the model still faces challenges with tiny objects, crowded scenes, and false detections, the experimental results demonstrate the benefits of domain-specific fine-tuning for aerial object detection.

---

**Submitted by:** Muhammad Abdullah Awan  
**Roll Number:** F2023376238  
**Course:** AI 375 – Computer Vision  
**Section:** A2  
**Assignment:** 2

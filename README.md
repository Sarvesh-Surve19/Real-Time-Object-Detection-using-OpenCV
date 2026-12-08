# Real-Time Object Detection using OpenCV and YOLOv8

A reproducible data-science and computer-vision project that captures webcam frames, detects objects with a pretrained YOLOv8n model, and displays annotated results in real time through OpenCV.

This project was prepared from the accompanying academic report for **Sheth N.K.T.T. College, Thane — TY.BSc.DS (2026–2027)**. The traffic-monitoring framing focuses on COCO classes such as `person`, `car`, `motorcycle`, `bus`, and `truck`, while the supplied webcam observations include `person`, `bottle`, and `clock` detections.

## Project objective

The system demonstrates a low-cost camera-based object detector that can:

- Capture live video from a laptop webcam.
- Run pretrained Ultralytics YOLOv8n inference on each frame.
- Use a confidence threshold of `0.50` to filter weak detections.
- Draw bounding boxes, class labels, confidence values, and FPS on the live feed.
- Safely release the camera and close the window when `q` or Escape is pressed.
- Summarize the confidence observations recorded in the academic report.

The project uses pretrained weights directly. It does **not** train a custom model, perform license-plate recognition, track objects over time, count vehicles across frames, or claim production-grade traffic analytics.

## Repository contents

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   └── .gitkeep                         # Dataset placeholder; COCO is not duplicated here
├── docs/
│   ├── methodology.md
│   └── project-report.pdf               # Supplied academic project report
├── results/
│   ├── confidence_scores.csv            # Values reported from the webcam annexure
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── realtime_detector.py             # Live webcam detection application
│   └── analyze_confidence.py            # Summary statistics and optional chart
└── tests/
    └── test_confidence_analysis.py      # Reproducibility checks for report values
```

## Technology and data

| Component | Choice |
| --- | --- |
| Language | Python 3.x |
| Computer vision | OpenCV (`opencv-python`) |
| Detection framework | Ultralytics YOLO |
| Model | YOLOv8n pretrained on COCO |
| Model input | Ultralytics preprocessing to 640 × 640 |
| Live input | Laptop webcam via `cv2.VideoCapture` |
| Default threshold | `0.50` |
| Evaluation data | Four confidence observations from the supplied report |
| Intended hardware | Ordinary laptop; CPU inference supported |

YOLOv8n is the nano variant, selected for speed and laptop-scale inference. COCO contains 80 object categories; the traffic-relevant categories described in the report include `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, and `traffic light`.

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first model run downloads `yolov8n.pt` from Ultralytics if the weights are not already available. Model weights are intentionally excluded from Git by `.gitignore`.

## Run the live detector

From the repository root:

```bash
python src/realtime_detector.py
```

The detector opens camera `0`, uses `yolov8n.pt`, and filters detections below `0.50`. Press `q` or Escape to exit.

Useful options:

```bash
# Select another camera and a different confidence threshold
python src/realtime_detector.py --camera 1 --confidence 0.50

# Use a fine-tuned model after training it separately
python src/realtime_detector.py --model runs/detect/train/weights/best.pt

# Save annotated frames as a video while displaying them
python src/realtime_detector.py --save-video results/detection.mp4
```

If the camera cannot be opened, check operating-system camera permissions, close other applications using the camera, or try another `--camera` index. In a headless server or notebook environment, use a recorded video or image pipeline instead of `cv2.imshow`.

## Analyze the report observations

The report records four example detections: person `0.83`, bottle `0.78`, clock `0.84`, and bottle `0.77`. Their mean confidence is approximately `0.81`.

```bash
python src/analyze_confidence.py
```

Generate a confidence bar chart with the `0.50` threshold marked:

```bash
python src/analyze_confidence.py \
  --plot results/confidence_scores.png
```

The values are stored in `results/confidence_scores.csv` and are not presented as a large-scale benchmark. They are illustrative observations from the supplied webcam run.

## Tests

Run the lightweight reproducibility tests with:

```bash
pytest -q
```

The tests confirm that all four report values are retained and that every value is above the configured `0.50` threshold. They do not require a webcam or model download.

## Methodology

The research workflow follows the report's applied data-science stages:

1. Identify the need for low-cost, camera-based monitoring.
2. Review YOLOv8 work on vehicle and pedestrian detection.
3. Install OpenCV and Ultralytics.
4. Load pretrained `yolov8n.pt` weights.
5. Capture frames using OpenCV.
6. Run inference with `conf=0.5`.
7. Visualize bounding boxes, labels, and confidence values.
8. Record confidence observations, published model metrics, and real-time FPS.
9. Interpret results, limitations, and future improvements.

For each frame, Ultralytics handles resizing/padding, normalization, color conversion as required by the model, confidence filtering, and non-maximum suppression. Frames that cannot be read are skipped safely by ending the capture loop.

## Findings from the supplied report

- The webcam capture, inference, annotation, and display pipeline worked correctly.
- The observed confidence values were `0.83`, `0.78`, `0.84`, and `0.77`, with a mean of about `0.81`.
- The report cites approximately `52% mAP@0.5` and `37.3% mAP@0.5:0.95` for YOLOv8n on the COCO validation benchmark; these are model benchmark figures, not a new evaluation performed by this repository.
- The report observed approximately `10–15 FPS` on a CPU-only laptop and notes that the exact speed should be replaced with a measured value for a particular machine.
- Large, well-lit, fully visible objects tend to receive higher confidence than small, occluded, or partially visible objects.
- Performance is expected to be lower for Indian traffic conditions such as auto-rickshaws, dense traffic, night scenes, and unusual vehicles because the model is not fine-tuned on local traffic data.

## Limitations

- The model is not fine-tuned on traffic-specific or India-specific data.
- CPU inference is slower than GPU inference.
- Accuracy can drop with poor lighting, heavy occlusion, and overlapping traffic.
- The application detects objects independently in each frame; it does not track identities or count vehicles over time.
- The report's confidence sample is small and should not be treated as a statistically representative evaluation.
- No custom dataset, training run, confusion matrix, or precision/recall benchmark is generated by the included live-demo code.

## Future scope

Potential extensions described in the report include:

- Fine-tune YOLOv8 on a labeled traffic dataset such as BDD100K or an India-specific dataset.
- Report precision, recall, F1, and mAP on a held-out traffic test set.
- Add ByteTrack or another multi-object tracker for vehicle counting.
- Add OCR-based license-plate recognition only with appropriate legal, privacy, and consent controls.
- Explore Raspberry Pi or Jetson Nano edge deployment.
- Compare YOLOv8n with YOLOv8s or YOLOv8m when hardware permits.
- Add local classes such as auto-rickshaws, cattle, and hand-carts.

## References

The report cites the following resources:

1. Sadik, A., Hossain, S., & Sayeed, A. (2024). *Real-Time Detection and Analysis of Vehicles and Pedestrians using Deep Learning*. arXiv:2404.08081.
2. Dou, H. et al. (2025). *Analysis of vehicle and pedestrian detection effects of improved YOLOv8 model in drone-assisted urban traffic monitoring system*. PLOS ONE. https://doi.org/10.1371/journal.pone.0314817
3. *Fine-Tuning YOLOv8 for Vehicle Detection and Traffic Congestion Estimation* (2025), EECSS Proceedings.
4. Oyewusi, F., Ajagbe, I., & Oseni, U. (2025). *Real-Time Object Detection for Road Safety: A YOLO-Based Approach for Sustainable Cities*.
5. Ultralytics YOLO documentation: https://docs.ultralytics.com
6. OpenCV documentation: https://docs.opencv.org
7. COCO dataset: https://cocodataset.org
8. Kaggle datasets: https://www.kaggle.com/datasets

## Academic report

The original supplied report is preserved at [`docs/project-report.pdf`](docs/project-report.pdf). It contains the introduction, literature review, methodology, data preparation, visualizations, model development, results, conclusion, future scope, references, and annexure code snippets.

## Responsible use

This repository is an educational prototype. Do not use it as the sole basis for traffic enforcement, identity decisions, emergency response, surveillance, or safety-critical action. Obtain consent where required, avoid collecting unnecessary personal data, and evaluate any deployment on representative local data before drawing operational conclusions.

## License

The source code is released under the MIT License. See [`LICENSE`](LICENSE).

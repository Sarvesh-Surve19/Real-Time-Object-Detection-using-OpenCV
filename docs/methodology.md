# Methodology Notes

This project uses an applied experimental workflow:

1. **Problem identification:** demonstrate low-cost visual monitoring using a standard webcam.
2. **Literature review:** use the supplied report's YOLOv8 traffic-detection references to frame the research gap.
3. **Data source:** use YOLOv8n weights pretrained on COCO 2017; webcam frames are used only for demonstration.
4. **Preprocessing:** Ultralytics handles model input resizing/padding, normalization, and non-maximum suppression. The OpenCV loop safely stops when a frame cannot be read.
5. **Inference:** each frame is passed to YOLOv8n with a configurable default confidence threshold of `0.50`.
6. **Visualization:** `results[0].plot()` draws bounding boxes, class labels, and confidence scores; the application adds live FPS.
7. **Analysis:** the report-derived CSV stores four observed confidence values and `analyze_confidence.py` calculates their mean, minimum, maximum, and optional bar chart.
8. **Evaluation boundary:** the reported COCO mAP values are published model benchmarks. The four confidence values are a small demonstration sample, not a new test-set evaluation.

## Pipeline

```text
Webcam frame
    ↓
OpenCV VideoCapture
    ↓
YOLOv8n inference (conf = 0.50)
    ↓
Confidence filtering + NMS
    ↓
Bounding boxes, labels, confidence, FPS
    ↓
OpenCV display / optional video output
```

The code is deliberately small so that it can later accept a fine-tuned `best.pt` model without changing the capture and visualization pipeline.

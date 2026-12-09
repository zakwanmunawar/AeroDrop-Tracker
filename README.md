# AeroDrop Tracker

Real-time aerial object detection, multi-object tracking, and spatial target-lock system built with **YOLO26n**, **ONNX Runtime**, **ByteTrack**, **OpenCV**, and **Streamlit**.

## Overview
AeroDrop Tracker detects aerial targets from live camera feeds or recorded drone footage, assigns persistent track IDs across frames, computes pixel offset errors relative to a central targeting crosshair, and validates target alignment over multiple consecutive frames before triggering a payload dispatch alert.

## Benchmarks & Model Details
* **Architecture:** YOLO26n (2.37M parameters)
* **Dataset:** 12-class aerial dataset (86,000+ annotations)
* **Detection Accuracy:** 22.1% mAP@50 (optimized for small top-down aerial objects under strict latency limits)
* **Inference Speed:** < 3 ms per frame (330+ FPS) on an NVIDIA Tesla T4 GPU via ONNX / TensorRT optimization

## Repository Structure
* `tracker.py` — Standalone OpenCV pipeline running `best.onnx` with ByteTrack (`persist=True`), crosshair intersection checks, leaky-counter stability validation, and audio/visual dispatch alerts.
* `dashboard.py` — Streamlit telemetry console (`1280x720` processing) supporting video/image uploads and live webcam feeds, displaying real-time X/Y pixel error metrics, frame-paced playback, and Web Audio alarm triggers.
* `export_model.py` — Exports trained PyTorch weights (`best.pt`) to ONNX format (`best.onnx`) for edge inference.
* `gpu.py` — Quick CUDA availability and GPU device verification utility.

## Pipeline Flow
```text
Video / Webcam Feed ─► Frame Resize & Preprocess ─► YOLO26n (ONNX) + ByteTrack
                                                              │
                                                              ▼
Payload Dispatch Alert ◄─ Multi-Frame Stability Check ◄─ Crosshair Offset & ROI Lock
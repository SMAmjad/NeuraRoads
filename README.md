# NeuraRoads — Advanced Driver Assistance System

![Python](https://img.shields.io/badge/Python-3.14-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14%20(CUDA%2013)-red)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-GPU-green)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20Jetson-lightgrey)
![License](https://img.shields.io/badge/License-MIT-yellow)

A real-time, **monocular** (single dashcam, no LiDAR/radar) driver-assistance
system. Give it any dashcam video and it produces a fully annotated output with
object detection, tracking, per-object distance and speed, time-to-collision,
lane detection, a bird's-eye-view map and prioritised ADAS warnings — all at once.

Built for a client in Hong Kong as a dashcam intelligence system, developed on a
GTX 1660 SUPER (6 GB) and designed to scale down to an NVIDIA Jetson Nano.

---

## Features

| # | Capability | How |
|---|------------|-----|
| 1 | **Object detection** (10 classes) | YOLOv8s trained on a 20k-image dashcam dataset (COCO fine-tune recipe included); ONNX Runtime GPU fast path |
| 2 | **Multi-object tracking** | ByteTrack (stable IDs, no appearance network) |
| 3 | **Distance estimation** (m) | Pinhole model on known real object heights + flat-road ground model, per-track smoothing |
| 4 | **Speed estimation** (km/h) | Per-track Kalman filter on distance (range rate) + ego speed from road optical flow |
| 5 | **Lane detection** | YOLOP (BDD100K) drivable-area + lane-line segmentation, classical CV fallback, temporal smoothing |
| 6 | **Bird's-eye view** | Metric top-down mini-map from camera calibration |
| 7 | **ADAS warnings** | Forward collision (TTC), pedestrian, lane departure, curve/direction — with icons, fade and pulse |
| + | Adaptive quality | Lane/BEV cadence auto-adjusts to protect FPS |

### The 10 classes
`0 Bicycle · 1 Bus · 2 Car · 3 Bike · 4 Pedestrian · 5 Ped on Bike · 6 Traffic Light · 7 Sign Board · 8 Train · 9 Truck`

Detections always show readable names (e.g. `Car`, `Truck`), never numeric ids.

---

## Architecture

```
Dashcam frame
     │
     ▼
 YOLOv8 detection ──► ByteTrack ──► Distance ──► Speed (ego + objects)
                                                      │
 Lane detection (YOLOP / classical) ◄─────────────────┤
                                                      ▼
            Collision + pedestrian + lane-departure assessment
                                  │
                                  ▼
             Warning system ──► Alert manager (priority, fade, pulse)
                                  │
                                  ▼
                 HUD renderer + bird's-eye view ──► annotated video
```

Icon priority: **Collision > Pedestrian > Lane Departure > Direction**.

### Output layout

```
Top bar    : FPS | NEURAROADS ADAS | ego speed | time
Center     : colour-coded boxes (name, ID, distance, speed, TTC)
             lanes + drivable area shaded (blue normal / red when leaving lane)
Top-right  : bird's-eye-view mini-map
Center-top : active ADAS icon + warning text
Bottom     : 3 closest objects bar graph + active-warnings list
```

---

## Requirements

| Component | Tested with |
|-----------|-------------|
| OS | Windows 11 x64 (Linux/WSL also supported) |
| GPU | NVIDIA GTX 1660 SUPER 6 GB (any CUDA GPU from Turing / sm_75 up) |
| NVIDIA driver | 580+ (CUDA 13) |
| Python | 3.14 |
| PyTorch | 2.14.1 + cu130 |
| ONNX Runtime | onnxruntime-gpu 1.32 (CUDA 13) |

A system-wide CUDA Toolkit is **not** required to run the project — PyTorch
ships the CUDA 13 runtime, and ONNX Runtime reuses it.

---

## Quick start

```powershell
# 1) Create the venv (repo root)
py -3.14 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2) GPU PyTorch first, then everything else
pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# 3) Keep the full OpenCV build (albumentations pulls the headless one)
pip uninstall -y opencv-python opencv-python-headless
pip install --no-cache-dir opencv-python==4.14.0.94

# 4) Check the GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Linux / WSL: `bash setup.sh`. Exact versions are pinned in `requirements.lock.txt`.
Full guide: [docs/INSTALLATION_GUIDE.md](docs/INSTALLATION_GUIDE.md).

### Run on a video
```powershell
python src/inference/inference_video.py --source data/raw/videos/dashcam_samples/drive.mp4
```
The annotated video is written to `src/results/videos/output_videos/`.

```powershell
python src/inference/inference_webcam.py --camera 0                      # webcam
python src/inference/batch_inference.py --input data/raw/videos/test_videos   # folder
python src/inference/inference_video.py --source clip.mp4 --no-detector  # lanes/HUD only
```

### Train the detector
```powershell
python src/scripts/prepare_dataset.py        # verify the dataset
python src/training/train_yolo.py            # COCO fine-tune (default)
python src/training/train_yolo.py --scratch  # random init instead
python src/training/export_model.py --format onnx   # fast inference path
```
Training settings live in `src/training/hyperparameters.yaml`. Keep `amp: false`
on GTX 16-series cards (FP16 training gives NaN losses there).

---

## Model & performance

Current shipped detector: **YOLOv8s trained from scratch**, 150 epochs, 20k train / 2k val images.

| Metric | Value |
|---|---|
| mAP50 (val) | 0.43 |
| mAP50-95 (val) | 0.24 |
| End-to-end FPS (300 frames of `drive.mp4`, GTX 1660 SUPER, ONNX Runtime CUDA) | ~19.7 |
| Per-frame time: detection / render / lane | 20.3 ms / 18.2 ms / 6.7 ms |

The default training recipe has since been switched to a **COCO-pretrained
fine-tune** (`src/training/hyperparameters.yaml`), which is expected to beat
these numbers clearly. That retraining has not been run yet; the table will be
updated once it is.

FPS is protected by the ONNX
Runtime GPU path, threaded video I/O, lane/BEV cadence control and the
adaptive-quality controller. Benchmark with:

```powershell
python src/scripts/benchmark.py --source data/raw/videos/dashcam_samples/drive.mp4 --frames 300
```

---

## Configuration

Everything is config-driven (nothing hard-coded):

- `configs/model_config.yaml` — detector, tracker, distance, speed, lane, BEV, pipeline, HUD.
- `configs/adas_thresholds.yaml` — danger bands, TTC levels, icons/messages, priorities.
- `configs/camera_calibration.yaml` — intrinsics, mounting height/pitch (run `src/scripts/calibrate_camera.py`).
- `configs/jetson_config.yaml` — Jetson Nano overlay (`--jetson` flag).

Device (CPU/GPU) is auto-detected.

> **Calibration matters.** Distances and speeds are only as good as the camera
> calibration. The shipped values are defaults for a ~70° FOV 1080p dashcam
> mounted at 1.25 m; calibrate for your camera with
> [docs/CALIBRATION_GUIDE.md](docs/CALIBRATION_GUIDE.md).

---

## Project structure

```
configs/                YAML configuration (model, ADAS thresholds, camera, Jetson)
data/
  annotations/          classes.txt, data.yaml
  datasets/             YOLO train/val/test (not in git)
  icons/                ADAS icons
  raw/videos/           sample dashcam clips
models/                 trained weights + ONNX exports (not in git)
src/
  core/                 detector, tracker, distance, speed, lane, BEV
  adas/                 collision, lane departure, warning system, alert manager
  pipeline/             single-frame engine + real-time runner
  utils/                config, logging, calibration, video I/O, metrics, HUD
  training/             training, validation, export
  inference/            video / webcam / batch entry points
  preprocessing/        frame extraction, annotation tools, augmentation
  scripts/              dataset prep, calibration, benchmark, TensorRT, setup
  deployment/           FastAPI service, Docker, Jetson Nano
  tests/                pytest suite
  notebooks/            data / training / performance / calibration
docs/                   installation, user manual, API, calibration, full docs
```

---

## Testing

```powershell
python -m pytest src/tests -q
```

## Deployment

- **API:** `uvicorn deployment.api.app:app --host 0.0.0.0 --port 8000` (run from `src/`) —
  see [docs/API_REFERENCE.md](docs/API_REFERENCE.md). Docker:
  `docker compose -f src/deployment/docker/docker-compose.yml up --build`.
- **Jetson Nano:** `bash src/deployment/jetson/install_jetson.sh`, then
  `bash src/deployment/jetson/optimize_jetson.sh`.

---

## Dataset

The 20,000-image training set (plus 2,000 validation) is not included in this
repository because of its size. It is heavily imbalanced (Car ≈ 55 %, Train ≈
0.01 %); `src/preprocessing/data_augmentation.py` can oversample rare classes.

Available on request — contact via [LinkedIn](https://www.linkedin.com/in/shkmamjad).

---

## Limitations

- Monocular distance/speed are estimates; accuracy depends on calibration and
  degrades for partially occluded or unusual objects.
- Rare classes (Train, Ped on Bike) have little training data and are detected
  less reliably than cars, buses and trucks.
- This is a driver-*assistance* research system, not a safety-certified product.

---

## License

MIT — see [LICENSE](LICENSE). Note that Ultralytics YOLO is AGPL-3.0; commercial
use of the trained detector may need an Ultralytics license.

## Author

**Sheikh Muhammad Amjad** — AI/ML Engineer
[LinkedIn](https://www.linkedin.com/in/shkmamjad) · [GitHub](https://github.com/SMAmjad) · [Email](mailto:shkmamjad@gmail.com)

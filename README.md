# IITB CV tasks — Racelogic lane/detection & Raspberry Pi stabilisation

Two standalone scripts, one per task:

| Task | Script | Input |
|---|---|---|
| 1. YOLOv8 detection of vehicles + roadside furniture, lane position, lane-change log | `drv1_detect_lanes.py` | `Drv1/VBOX0011 - Trim.mp4` (720×576, 25 fps, 25 min); detection also run on the Raspberry video |
| 2. Rotate → stabilise (optical flow / ORB feature matching) → quantify stability | `raspberry_stabilize.py` | `Raspberry_Cam/CAM2_2304x1296/Video_20FPS_CAM2_Rec_005.mp4` (2304×1296, 20 fps, 13.8 min) |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put the videos under `data/` (any path works; it is passed on the command line):

```
data/Drv1/VBOX0011 - Trim.mp4
data/Raspberry_Cam/Video_20FPS_CAM2_Rec_005.mp4
```

The pretrained weights (`yolov8m.pt`, `yolov8s-worldv2.pt`) download automatically on the first run.
If [ffmpeg](https://ffmpeg.org) is on the PATH (optional), output videos are re-encoded to H.264 automatically. They then play in browsers and OneDrive preview, and are several times smaller (the Drv1 video shrank from 983 MB to 288 MB).
Without ffmpeg they stay in OpenCV's `mp4v` format, which plays in VLC. `--keep-mp4v` skips the re-encode.
GPU is picked automatically (CUDA → Apple MPS → CPU); override with `--device cpu|cuda:0|mps`.
On a CPU-only machine the full Drv1 run takes several hours. Add `--det-stride 3` to run YOLO on every 3rd frame (lanes still run on every frame), or test a section first with `--start/--duration`.


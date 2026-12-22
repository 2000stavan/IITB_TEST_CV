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

The pretrained weights (`yolov8m.pt`, `yolov8s-worldv2.pt`) are included in this repo; if they are missing, they download automatically on the first run.
If [ffmpeg](https://ffmpeg.org) is on the PATH (optional), output videos are re-encoded to H.264 automatically. They then play in browsers and OneDrive preview, and are several times smaller (the Drv1 video shrank from 983 MB to 288 MB).
Without ffmpeg they stay in OpenCV's `mp4v` format, which plays in VLC. `--keep-mp4v` skips the re-encode.
GPU is picked automatically (CUDA → Apple MPS → CPU); override with `--device cpu|cuda:0|mps`.
On a CPU-only machine the full Drv1 run takes several hours. Add `--det-stride 3` to run YOLO on every 3rd frame (lanes still run on every frame), or test a section first with `--start/--duration`.

The output videos (`.mp4`) named below are not in this repo because they exceed GitHub's 100 MB file limit. The scripts regenerate them.

## Task 1: Racelogic camera (`drv1_detect_lanes.py`)

```bash
python drv1_detect_lanes.py --input "data/Drv1/VBOX0011 - Trim.mp4" --out outputs/drv1
# quick check on a 1-minute section:
python drv1_detect_lanes.py --input "data/Drv1/VBOX0011 - Trim.mp4" --out outputs/drv1_clip --start 1380 --duration 60 --debug
```

**Detection.** Vehicles (car, motorcycle, bus, truck, bicycle) come from **YOLOv8m with COCO weights**, tracked with ByteTrack so each vehicle keeps an ID.
COCO has no street-light, sign-board or pole classes. Roadside furniture therefore also uses **YOLOv8-World v2**, an open-vocabulary YOLOv8 with pretrained weights. It is prompted with
`street light, traffic light, traffic sign, sign board, billboard, utility pole, bench, traffic cone, guard rail`.
Its boxes are merged with COCO's `traffic light / stop sign / bench / fire hydrant / parking meter` by class-agnostic NMS.
Open-vocabulary boxes that lie mostly inside a detected vehicle are dropped, because the open-vocabulary model otherwise labelled truck bodies as billboards or shelters (the "bus stop shelter" prompt was removed for the same reason).
`--furniture-model none` gives a pure-COCO YOLOv8 run.

**YOLOv8 on both videos.** The brief says to run YOLOv8 "on both the video", so the same detector also runs on the stabilised Raspberry video.
Lane finding is switched off there (`--no-lanes`), because that camera looks up at the tree canopy and never sees lane markings:

```bash
# run after Task 2, which produces outputs/raspberry/stabilized.mp4
python drv1_detect_lanes.py --input outputs/raspberry/stabilized.mp4 --out outputs/raspberry_detections --no-lanes
```

**Lane position.** Classical CV, ~300 fps:
1. Inverse perspective mapping to a bird's-eye view of the road ahead. The trapezoid is built from the vanishing point (`--vp 352 352`) and is calibrated for this camera; the defaults make the lane lines vertical in the bird's-eye view.
2. Paint mask: pixels much brighter than the local road surface, or saturated yellow.
3. Histogram peaks → sliding windows → polynomial fit for each marking. Each marking is classified **solid or dashed** by how much of its height is covered by paint.
4. Markings are tracked across frames. The car's own lane is bounded by the nearest marking on each side, which gives:
   * **lateral offset** in lane-widths (0 = centred, −0.5 = on the left line);
   * **lane index from the left**: the number of markings between the solid left road edge and the car (Indian roads are left-hand traffic, so lane 1 is the slow lane).
5. **Lane-change events** (times are relative to the start of the trimmed file `VBOX0011 - Trim.mp4`; `Drv1 Video TrimInfo.jpg` shows it was cut from a ~58-min original, but not the exact offset):
   * `marking-crossing`: a tracked marking passes under the car. It must clear a hysteresis margin and persist for 4 frames. A marking moving from right to left means a change to the RIGHT.
   * `inferred-lane-index`: the stable lane index changes without a crossing being seen, for example while an overtaken truck hides the line.

**Outputs** (`outputs/drv1/`)

| File | Content |
|---|---|
| `annotated.mp4` | boxes + track IDs; lane markings in green (solid) or yellow (dashed); ego lane shaded; HUD with lane index, offset and last lane change |
| `detections.csv` | frame, time, group (vehicle/furniture), class, conf, track_id, source model, box |
| `lane_log.csv` | per frame: lane index, offset, bird's-eye marking positions, solid flags, event |
| `lane_events.csv` | every lane change: frame, time, mm:ss, direction, from → to lane, method |
| `summary.json` | unique tracked objects per class, lane-change counts, settings |
| `bev_debug.mp4` | (`--debug`) bird's-eye view + paint mask + fitted markings |

## Task 2: Raspberry Pi camera (`raspberry_stabilize.py`)

```bash
python raspberry_stabilize.py --input data/Raspberry_Cam/Video_20FPS_CAM2_Rec_005.mp4 --out outputs/raspberry --rotate 180 \
    --frame-log data/Raspberry_Cam/Frames_20FPS_CAM2_Rec_005.txt
# feature-matching variant
python raspberry_stabilize.py ... --method orb
```

1. **Rotate.** The camera is mounted upside-down, so the default is `--rotate 180` (also 0/90/270).
2. **Stabilise.** The motion between frames comes from Shi-Tomasi corners and pyramidal Lucas-Kanade optical flow, with a forward-backward check (`--method flow`, the default), or from ORB features with Hamming matching (`--method orb`).
   It is fitted as a RANSAC similarity transform **about the image centre**.
   Fitting about the top-left corner would turn the zoom from driving forward into a large fake translation drift.
   The motion is integrated into a camera trajectory (x, y, roll, log-scale) and smoothed with a Gaussian (σ = 15 frames ≈ 0.75 s).
   Each frame is then warped by *smoothed − raw*, so only shake is removed and turns are kept.
   A fixed 8 % centre zoom hides the warp borders.
   On big jolts the needed correction can exceed that margin, which would show black borders.
   For those frames the correction is scaled down just enough to keep the crop window inside the real image, easing in and out smoothly.
   The share of frames affected is reported in `stability_metrics.json` as `border_clamp`.
3. **Quantify.** The same measurement runs on the rotated original (with the same 8 % zoom, so both cover the same field of view) and on the stabilised output. Pixel values are at the 640-px analysis width:

| Metric | Meaning |
|---|---|
| `mean_interframe_displacement_px` | mean optical-flow magnitude of tracked corners between consecutive frames (as asked) |
| `jitter_displacement_px` | high-frequency part of the global inter-frame motion (motion minus its 11-frame moving average) |
| `std_dx_px`, `std_dy_px`, `std_dtheta_deg` | std of the global frame-to-frame translation and roll |
| `corner_trajectory_variance_px2` | corners tracked through 30-frame windows; each track is detrended (moving average, r = 5), then var_x + var_y is averaged over corners |
| `common_mode_trajectory_variance_px2` | same, but on the per-frame *median* residual across all corners, i.e. only the motion shared by every point (camera shake) |

Why both corner metrics: this camera looks up into a tree canopy while driving.
Near branches have strong parallax and leaves move on their own, so much of the raw corner motion is scene motion that no 2-D stabiliser can (or should) remove.
The common-mode and jitter metrics isolate the camera shake.

`--frame-log` is optional. It reads the recorder's per-frame capture times (`Frames_20FPS_CAM2_Rec_005.txt`), which the time axis of `trajectory.csv` and `trajectory.png` then uses.
`stability_metrics.json` also reports the real capture rate and any dropped-frame gaps, which the video container hides.

Output videos are written 1280 px wide by default to keep them manageable; use `--output-width 0` for the native 2304×1296.

**Outputs** (`outputs/raspberry/`): `rotated.mp4`, `stabilized.mp4`, `compare_side_by_side.mp4`, `stability_metrics.json`, `trajectory.csv`, `trajectory.png`, `interframe_displacement.png`.

## Results on the supplied videos

These are from running on an Apple-silicon Mac (MPS). Run times: YOLO + lanes on the 25-min Drv1 video, 63 min (~10 fps); Raspberry stabilisation, ~25 min; YOLO on the Raspberry video, ~24 min.
The `processing_s` of 196 s in `outputs/drv1/summary.json` is from a later re-run of the lane logic that reused the saved detections (`--detections-csv`).

### Task 1: Racelogic detections (unique ByteTrack IDs seen in ≥ 3 frames)

| Vehicles | | Roadside furniture | |
|---|---:|---|---:|
| car | 636 | street light | 500 |
| truck | 293 | sign board | 24 |
| bus | 77 | traffic sign | 21 |
| motorcycle | 27 | billboard | 18 |
|  |  | traffic light | 14 |
|  |  | traffic cone | 1 |
|  |  | fire hydrant | 1 |

These counts are per track, so a vehicle that is lost and picked up again counts twice. They are an indication, not ground truth.
The street-light count includes every pole along the highway, because the open-vocabulary model calls most poles street lights.

### Task 1: lane position and lane changes

The car spends most of the drive in lane 1, the left (slow) lane of a two-lane carriageway. The lane index is known for 99.5 % of frames.
21 lane changes were logged (`outputs/drv1/lane_events.csv`). Each one was checked against frames sampled at t−2 s, t and t+2 s:

| # | Time | Direction | From → to | Method | Frame check |
|---|---|---|---|---|---|
| 1 | 00:15.60 | LEFT | ? → ? | marking-crossing | ✗ false positive: following a tanker on a bridge, no paint visible |
| 2 | 01:08.84 | RIGHT | 1 → 2 | inferred-lane-index | ✓ |
| 3 | 05:53.44 | LEFT | 2 → 1 | inferred-lane-index | ✗ false positive: rock cutting, car stays in lane 1 |
| 4 | 06:51.92 | RIGHT | 1 → 2 | marking-crossing | ✓ |
| 5 | 06:57.88 | LEFT | 2 → 1 | inferred-lane-index | ✓ |
| 6 | 07:23.24 | RIGHT | 1 → 2 | marking-crossing | ✓ |
| 7 | 07:29.64 | LEFT | 2 → 1 | inferred-lane-index | ✓ |
| 8 | 09:06.76 | RIGHT | 1 → 2 | marking-crossing | ✓ |
| 9 | 09:15.60 | LEFT | 2 → 1 | inferred-lane-index | ✓ |
| 10 | 10:03.04 | LEFT | ? → ? | marking-crossing | ✓ return to lane 1; the preceding move right was missed |
| 11 | 12:56.48 | RIGHT | 1 → 2 | inferred-lane-index | ✓ |
| 12 | 13:16.92 | LEFT | 2 → 1 | inferred-lane-index | ✓ |
| 13 | 15:01.31 | RIGHT | 1 → 2 | inferred-lane-index | ✓ |
| 14 | 15:17.67 | LEFT | 2 → 1 | inferred-lane-index | ✓ |
| 15 | 16:46.91 | RIGHT | 1 → 2 | inferred-lane-index | ✓ |
| 16 | 17:23.39 | LEFT | 2 → 1 | marking-crossing | ✓ |
| 17 | 19:21.51 | RIGHT | 1 → 2 | marking-crossing | ✓ |
| 18 | 19:42.23 | LEFT | 2 → 1 | inferred-lane-index | ✓ |
| 19 | 23:15.35 | RIGHT | 1 → 2 | marking-crossing | ✓ |
| 20 | 23:46.23 | LEFT | 2 → 1 | inferred-lane-index | ✓ |
| 21 | 23:55.91 | LEFT | ? → ? | marking-crossing | ✓ return to lane 1; the preceding move right (~23:50) was missed |

Result: 19 of 21 events are correct, with 2 false positives and 2 missed changes, so precision and recall are both ≈ 90 %.
Most events are overtakes: a RIGHT change into lane 2 followed by a LEFT return.

### Task 1 on the Raspberry video: YOLOv8 detections (`outputs/raspberry_detections/`)

| Vehicles | | Roadside furniture | |
|---|---:|---|---:|
| car | 442 | traffic cone | 56 |
| motorcycle | 221 | street light | 50 |
| truck | 120 | fire hydrant | 9 |
| bus | 24 | traffic sign | 8 |
| bicycle | 23 | sign board | 7 |
|  |  | bench | 6 |
|  |  | stop sign | 5 |
|  |  | parking meter | 1 |

This is a campus road lined with trees: parked cars, motorbikes and auto-rickshaws, plus orange barrier cones. A spot-check of sampled frames for each class found the boxes plausible.
Counts are per track, so they overstate the number of distinct objects.

### Task 2: stability before / after (full 13.8-min video, optical-flow method)

| Metric | Before | After | Reduction |
|---|---:|---:|---:|
| Mean inter-frame corner displacement (px) | 4.188 | 3.748 | 10.5 % |
| High-frequency jitter displacement (px) | 1.496 | 0.548 | 63.3 % |
| Std of inter-frame dx (px) | 3.093 | 2.389 | 22.8 % |
| Std of inter-frame dy (px) | 1.781 | 0.808 | 54.6 % |
| Std of inter-frame roll (deg) | 0.168 | 0.129 | 23.4 % |
| Corner trajectory variance, per corner (px²) | 32.874 | 29.784 | 9.4 % |
| Corner trajectory variance, common mode (px²) | 8.165 | 2.043 | 75.0 % |

Camera shake is clearly removed: jitter is down 63 %, common-mode trajectory variance down 75 %, and the spikes of up to 40 px in `interframe_displacement.png` are flattened. The output has no black borders: the clamp reduced the correction on 11 % of frames (the biggest jolts).
The raw per-corner metrics fall only ~10 %. The remaining motion is forward-driving parallax and moving foliage, which a 2-D stabiliser should leave alone.
With `--method orb` (feature matching), a 30-s test clip gave a 74 % common-mode reduction versus 82 % for optical flow on the same clip.

**Frame log.** `Frames_20FPS_CAM2_Rec_005.txt` has 16575 entries, one per video frame. The real capture rate is 19.98 fps.
It shows 4 dropped-frame gaps (0.10 s at 0 s, 0.41 s at 169 s, 0.42 s at 580 s, 0.15 s at 611 s), which the MP4 container does not show. With so few gaps, the metrics above are unaffected.

### Limitations / possible improvements
* Lane finding is classical (bird's-eye view + paint mask). It fails where paint is missing or hidden (bridges, close trucks), which is why the lane index is also inferred.
  A learned lane model (e.g. UFLD or CLRNet) would be more robust, but would go beyond "pretrained YOLOv8".
* The bird's-eye calibration (`--vp`, `--roi-*`) is fixed for this camera. Re-tune it with `--debug` for a different mounting.
* For fast re-runs of the lane logic, `--detections-csv outputs/drv1/detections.csv` reuses saved detections and skips YOLO (~3 min instead of ~1 h).
* COCO YOLOv8 occasionally labels a large green highway sign gantry as a "truck". Furniture boxes inside a vehicle box are suppressed (needed to stop truck bodies being called billboards), so such a sign is then missed as furniture.


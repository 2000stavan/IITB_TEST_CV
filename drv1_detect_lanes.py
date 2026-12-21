#!/usr/bin/env python3
"""
Task 1 - Racelogic (VBOX) dash-cam: object detection + lane position + lane-change log.

Detection (pretrained, no fine-tuning)
--------------------------------------
* Vehicles: YOLOv8 (COCO weights, default yolov8m.pt) classes
  car, motorcycle, bus, truck, bicycle - tracked with ByteTrack so every
  vehicle gets a persistent ID.
* Roadside furniture: COCO only covers traffic light, stop sign, bench,
  fire hydrant and parking meter, so street lights, sign boards, poles etc.
  are detected with YOLOv8-World (open-vocabulary YOLOv8, default
  yolov8s-worldv2.pt) prompted with a furniture vocabulary.  The COCO
  furniture classes are merged in and duplicates removed (class-agnostic NMS).
  Use --furniture-model none to run COCO YOLOv8 only.

Lane position (classical CV, runs every frame)
----------------------------------------------
1. Bird's-eye view (inverse perspective mapping) of the road in front of the
   bonnet, from a trapezoid defined by the vanishing point (--vp) and two
   image rows (--roi-top / --roi-bottom).  Defaults are calibrated for the
   720x576 VBOX camera supplied.
2. Lane-paint mask: pixels much brighter than their neighbourhood (white
   paint) or yellow in HLS.
3. Column histogram -> peaks -> sliding-window search -> 2nd-order fit per
   lane marking.  Each marking is classified solid / dashed from its
   vertical coverage.
4. Markings are tracked over time (nearest-neighbour association, short
   memory for gaps between dashes).  The ego vehicle sits at the BEV centre
   column; the lane it is in is bounded by the nearest marking on each side.
     - lateral offset in lane  = (ego_x - lane_centre) / lane_width
     - lane index (1 = leftmost lane) from the markings to the left of the
       car, anchored on the solid road-edge line when visible; otherwise
       propagated through lane-change events.
5. Lane change: a tracked marking that crosses the ego column (with
   hysteresis and a minimum duration) => LEFT (marking moved left-to-right
   in the image) or RIGHT change, logged with time stamp and frame number.

Outputs (in --out)
------------------
  annotated.mp4         boxes, lane overlay, HUD
  detections.csv        frame, time, group, class, conf, track_id, box
  lane_log.csv          per-frame lane index, offset, marking positions
  lane_events.csv       lane-change events
  summary.json          counts and run settings
  bev_debug.mp4         (with --debug) bird's-eye mask with fitted markings

Usage
-----
    python drv1_detect_lanes.py --input "data/Drv1/VBOX0011 - Trim.mp4" --out outputs/drv1
    python drv1_detect_lanes.py ... --start 600 --duration 60      # a 1-minute clip
"""
import argparse
import csv
import json
import os
import time
from collections import Counter, deque

import cv2
import numpy as np

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}
COCO_FURNITURE = {"traffic light", "stop sign", "bench", "fire hydrant", "parking meter"}
WORLD_FURNITURE = ["street light", "traffic light", "traffic sign", "sign board", "billboard",
                   "utility pole", "bench", "traffic cone", "guard rail"]

COLORS = {"vehicle": (0, 200, 255), "furniture": (255, 120, 0)}


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
def to_h264(path):
    """Re-encode an OpenCV mp4v file to H.264 (plays in browsers / OneDrive preview, several times smaller).
    Needs ffmpeg on PATH; otherwise the mp4v file is kept unchanged."""
    import shutil, subprocess
    if not os.path.exists(path) or shutil.which("ffmpeg") is None:
        return False
    tmp = path[:-4] + ".h264.tmp.mp4"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp])
    if r.returncode == 0 and os.path.getsize(tmp) > 0:
        os.replace(tmp, path)
        return True
    if os.path.exists(tmp):
        os.remove(tmp)
    return False


def pick_device(dev):
    if dev != "auto":
        return dev
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def nms_agnostic(dets, iou_thr=0.5):
    """dets: list of dicts with 'box' and 'conf'. Keeps highest-confidence box per overlap."""
    if not dets:
        return dets
    boxes = np.array([d["box"] for d in dets], float)
    order = np.argsort([-d["conf"] for d in dets])
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iou = inter / (a[i] + a[order[1:]] - inter + 1e-9)
        order = order[1:][iou < iou_thr]
    return [dets[i] for i in keep]


def overlap_frac(a, b):
    """fraction of box a covered by box b"""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


class Detector:
    def __init__(self, vehicle_model, furniture_model, conf, furniture_conf, imgsz, device, tracker):
        from ultralytics import YOLO
        self.device, self.conf, self.fconf, self.imgsz, self.tracker = device, conf, furniture_conf, imgsz, tracker
        self.coco = YOLO(vehicle_model)
        names = self.coco.names
        self.coco_ids = [i for i, n in names.items() if n in VEHICLE_CLASSES | COCO_FURNITURE]
        self.world = None
        if furniture_model and furniture_model.lower() != "none":
            try:
                self.world = YOLO(furniture_model)
                self.world.set_classes(WORLD_FURNITURE)
            except Exception as e:
                print(f"[warn] YOLO-World unavailable ({e}); furniture limited to COCO classes")
                self.world = None

    def __call__(self, frame):
        dets = []
        r = self.coco.track(frame, persist=True, conf=self.conf, imgsz=self.imgsz,
                            device=self.device, tracker=self.tracker, verbose=False)[0]
        furn = []
        keep = set(self.coco_ids)
        for b in r.boxes:
            if int(b.cls) not in keep:          # filter here: classes= is slow on MPS
                continue
            name = r.names[int(b.cls)]
            d = dict(cls=name, conf=float(b.conf), box=b.xyxy[0].tolist(),
                     tid=int(b.id) if b.id is not None else -1, src="yolov8")
            if name in VEHICLE_CLASSES:
                d["group"] = "vehicle"; dets.append(d)
            else:
                d["group"] = "furniture"; furn.append(d)
        if self.world is not None:
            rw = self.world.track(frame, persist=True, conf=self.fconf, imgsz=self.imgsz,
                                  device=self.device, tracker=self.tracker, verbose=False)[0]
            for b in rw.boxes:
                furn.append(dict(cls=rw.names[int(b.cls)], conf=float(b.conf), box=b.xyxy[0].tolist(),
                                 tid=int(b.id) if b.id is not None else -1, src="yolov8-world",
                                 group="furniture"))
        furn = nms_agnostic(furn, 0.5)
        # open-vocabulary false positives often sit on trucks/buses: drop furniture
        # boxes that lie mostly inside a detected vehicle
        vb = [d["box"] for d in dets]
        furn = [f for f in furn if max((overlap_frac(f["box"], v) for v in vb), default=0) < 0.6]
        return dets + furn


# --------------------------------------------------------------------------- #
# Lane detection
# --------------------------------------------------------------------------- #
class LaneDetector:
    def __init__(self, frame_w, frame_h, vp, roi_top, roi_bottom, bottom_half_width, bev=(600, 600)):
        self.W, self.H = frame_w, frame_h
        self.bw, self.bh = bev
        vx, vy = vp
        # trapezoid whose sides pass through the vanishing point
        xb0, xb1 = vx - bottom_half_width, vx + bottom_half_width
        k = (roi_top - vy) / (roi_bottom - vy)
        xt0, xt1 = vx + (xb0 - vx) * k, vx + (xb1 - vx) * k
        self.src = np.float32([[xt0, roi_top], [xt1, roi_top], [xb1, roi_bottom], [xb0, roi_bottom]])
        dst = np.float32([[0, 0], [self.bw, 0], [self.bw, self.bh], [0, self.bh]])
        self.M = cv2.getPerspectiveTransform(self.src, dst)
        self.Minv = cv2.getPerspectiveTransform(dst, self.src)
        # ego position = camera centre column at the bottom row
        self.ego_x = (self.W / 2 - xb0) / (xb1 - xb0) * self.bw
        self.min_sep = 0.25 * self.bw  # minimum spacing between markings (BEV px)

    def mask(self, frame):
        bev = cv2.warpPerspective(frame, self.M, (self.bw, self.bh), flags=cv2.INTER_LINEAR)
        hls = cv2.cvtColor(bev, cv2.COLOR_BGR2HLS)
        L = hls[:, :, 1].astype(np.int16)
        # bright relative to local road surface (robust to shadows / exposure)
        local = cv2.blur(L, (41, 41)).astype(np.int16)
        white = (L - local > 14) & (L > 105)
        yellow = (hls[:, :, 0] > 15) & (hls[:, :, 0] < 35) & (hls[:, :, 2] > 140) & (L - local > 10)
        m = ((white | yellow) * 255).astype(np.uint8)
        # keep thin, mostly-vertical structures (paint), drop blobs
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)))
        return bev, m

    def find_markings(self, m, nwin=12, margin=22, minpix=25):
        h, w = m.shape
        hist = m[h // 3:].sum(0).astype(float) / 255
        hist = np.convolve(hist, np.ones(15) / 15, mode="same")
        peaks = []
        hh = hist.copy()
        while True:
            x = int(hh.argmax())
            if hh[x] < 6:                         # need at least ~6 rows of paint
                break
            peaks.append(x)
            hh[max(0, x - int(self.min_sep)):x + int(self.min_sep)] = 0
        ys, xs = m.nonzero()
        wh = h // nwin
        out = []
        for x0 in sorted(peaks):
            cx, px, py, hit = x0, [], [], 0
            for wi in range(nwin):
                y_lo, y_hi = h - (wi + 1) * wh, h - wi * wh
                sel = (ys >= y_lo) & (ys < y_hi) & (xs >= cx - margin) & (xs < cx + margin)
                n = int(sel.sum())
                if n >= minpix:
                    hit += 1
                    px.append(xs[sel]); py.append(ys[sel])
                    cx = int(xs[sel].mean())
            if hit < 3:
                continue
            px, py = np.concatenate(px), np.concatenate(py)
            deg = 2 if hit >= 6 else 1
            fit = np.polyfit(py, px, deg)
            if deg == 1:
                fit = np.r_[0.0, fit]
            xb = float(np.polyval(fit, h - 1))
            if abs(fit[0]) > 2e-3 or not (-0.2 * w < xb < 1.2 * w):   # implausibly curved / off-screen
                continue
            coverage = hit / nwin
            out.append(dict(x=xb, fit=fit, coverage=coverage, solid=coverage >= 0.8))
        return out


class LaneTracker:
    """Tracks markings in BEV, derives ego lane, lane index and lane-change events."""

    def __init__(self, ego_x, bev_w, fps, max_missing=12, assoc=35, cross_margin=12, confirm=4):
        self.ego, self.bw, self.fps = ego_x, bev_w, fps
        self.tracks = {}          # id -> dict(x, side, missing, age, solid_votes, crossed_frames)
        self.next_id = 0
        self.max_missing, self.assoc, self.margin, self.confirm = max_missing, assoc, cross_margin, confirm
        self.lane_width = 0.40 * bev_w
        self.lane_index = None
        self.events = []
        self.last_event_frame = -10 ** 9
        self.prev_LR = None
        self.last_jump_frame = -10 ** 9   # last frame the ego-lane boundaries jumped by ~1 lane
        self.last_jump_dir = None
        self.off_hist = deque(maxlen=int(3 * fps))

    def _side(self, x):
        if x < self.ego - self.margin:
            return "L"
        if x > self.ego + self.margin:
            return "R"
        return None

    def update(self, marks, frame_idx):
        # association (greedy nearest)
        unmatched = list(range(len(marks)))
        for tid, t in sorted(self.tracks.items(), key=lambda kv: kv[1]["missing"]):
            if not unmatched:
                break
            d = [abs(marks[i]["x"] - t["x"]) for i in unmatched]
            j = int(np.argmin(d))
            if d[j] < self.assoc:
                m = marks[unmatched.pop(j)]
                t["x"] = 0.6 * m["x"] + 0.4 * t["x"]
                t["missing"] = 0; t["age"] += 1
                t["solid"] = 0.9 * t["solid"] + 0.1 * float(m["solid"])
                t["seen"] = True
            else:
                t["seen"] = False
        for tid, t in self.tracks.items():
            if not t.get("seen"):
                t["missing"] += 1
            t["seen"] = False
        for i in unmatched:
            m = marks[i]
            self.tracks[self.next_id] = dict(x=m["x"], missing=0, age=1, solid=float(m["solid"]),
                                             side=self._side(m["x"]), pending=None, seen=False)
            self.next_id += 1
        self.tracks = {k: v for k, v in self.tracks.items() if v["missing"] <= self.max_missing}

        # crossing detection (candidate; confirmed below against the offset signature)
        event, cand = None, None
        for tid, t in self.tracks.items():
            s = self._side(t["x"])
            # only long-lived dashed dividers count: solid lines are road edges / shoulders
            if s is None or t["age"] < 10 or t["solid"] > 0.5:
                continue
            if t["side"] is None:
                t["side"] = s
            elif s != t["side"]:
                t["pending"] = (t["pending"] or 0) + 1
                if t["pending"] >= self.confirm and frame_idx - self.last_event_frame > self.fps:
                    # marking moved from R->L means the car moved right
                    cand = "RIGHT" if t["side"] == "R" else "LEFT"
                    t["side"], t["pending"] = s, None
                elif t["pending"] >= self.confirm:
                    t["side"], t["pending"] = s, None
            else:
                t["pending"] = None

        live = sorted([t for t in self.tracks.values() if t["missing"] <= 3], key=lambda t: t["x"])
        left = [t for t in live if t["x"] < self.ego]
        right = [t for t in live if t["x"] >= self.ego]
        L = left[-1]["x"] if left else None
        R = right[0]["x"] if right else None
        if L is not None and R is not None and 0.25 * self.bw < R - L < 0.7 * self.bw:
            self.lane_width = 0.95 * self.lane_width + 0.05 * (R - L)
        if L is None and R is not None:
            L = R - self.lane_width
        if R is None and L is not None:
            R = L + self.lane_width
        offset = None
        if L is not None and R is not None:
            offset = (self.ego - (L + R) / 2) / max(R - L, 1)
            # a genuine lane change swaps the ego-lane boundary for the next marking,
            # i.e. L or R jumps by about one lane width
            # and the in-lane offset shows the signature: drift towards one line
            # (|offset| -> 0.5) then restart from the opposite side of the new lane.
            if self.prev_LR is not None:
                pL, pR = self.prev_LR
                if max(abs(L - pL), abs(R - pR)) > 0.5 * self.lane_width:
                    pre = [o for f, o in self.off_hist if f >= frame_idx - 2 * self.fps]
                    d = None
                    if pre and max(pre) > 0.25 and offset < -0.15:
                        d = "RIGHT"
                    elif pre and min(pre) < -0.25 and offset > 0.15:
                        d = "LEFT"
                    if d:
                        self.last_jump_frame, self.last_jump_dir = frame_idx, d
            self.prev_LR = (L, R)
            self.off_hist.append((frame_idx, offset))
        if cand and frame_idx - self.last_jump_frame <= 1.5 * self.fps and cand == self.last_jump_dir:
            event = cand
            self.last_event_frame = frame_idx

        # lane index from markings: anchor on a solid left road-edge line
        idx_obs = None
        if left:
            solid_left = [i for i, t in enumerate(left) if t["solid"] > 0.5]
            if solid_left:
                idx_obs = len(left) - solid_left[-1]     # markings between edge and car
        prev = self.lane_index
        if event:
            if self.lane_index is not None:
                new = self.lane_index + (-1 if event == "LEFT" else 1)
                if new < 1:            # contradicts the index estimate: index was wrong
                    prev, new = None, None
                self.lane_index = new
            self.events.append(dict(frame=frame_idx, time_s=frame_idx / self.fps, direction=event,
                                    from_lane=prev, to_lane=self.lane_index, method="marking-crossing"))
        if idx_obs is not None:
            # observation overrides only when stable (10 of the last 15 frames)
            self._obs_hist = getattr(self, "_obs_hist", [])[-14:] + [idx_obs]
            val, cnt = Counter(self._obs_hist).most_common(1)[0]
            if cnt >= 10 and val != self.lane_index:
                recent_event = frame_idx - self.last_event_frame <= 3 * self.fps
                recent_jump = frame_idx - self.last_jump_frame <= 3 * self.fps
                if self.lane_index is None:
                    self.lane_index = val                      # initialisation
                elif recent_event:
                    if self.events[-1]["to_lane"] in (None, val):
                        self.events[-1]["to_lane"] = val
                    self.lane_index = val
                elif (recent_jump and abs(val - self.lane_index) == 1 and
                      self.last_jump_dir == ("LEFT" if val < self.lane_index else "RIGHT")):
                    # lane changed while the crossing itself was not seen (occlusion, faded paint):
                    # log it as an inferred event at the moment the new lane was confirmed
                    event = "LEFT" if val < self.lane_index else "RIGHT"
                    self.events.append(dict(frame=frame_idx, time_s=frame_idx / self.fps, direction=event,
                                            from_lane=self.lane_index, to_lane=val, method="inferred-lane-index"))
                    self.last_event_frame = frame_idx
                    self.lane_index = val
                elif frame_idx - self.last_event_frame > 20 * self.fps and cnt == 15:
                    # long-term disagreement without any boundary jump: re-anchor silently
                    self.lane_index = val
        right_solid = bool(right and right[0]["solid"] > 0.5)
        return dict(L=L, R=R, offset=offset, lane_index=self.lane_index, event=event,
                    n_marks=len(live), left_solid=bool(left and left[-1]["solid"] > 0.5),
                    right_solid=right_solid)


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def draw_lane_overlay(frame, lane, marks, ld):
    h = ld.bh
    ys = np.linspace(0, h - 1, 30)
    over = np.zeros_like(frame)
    for m in marks:
        xs = np.polyval(m["fit"], ys)
        pts = cv2.perspectiveTransform(np.c_[xs, ys].reshape(-1, 1, 2).astype(np.float32), ld.Minv)
        cv2.polylines(over, [pts.astype(np.int32)], False, (0, 255, 0) if m["solid"] else (0, 255, 255), 4)
    if lane["L"] is not None and lane["R"] is not None:
        poly = np.float32([[lane["L"], 0], [lane["R"], 0], [lane["R"], h], [lane["L"], h]]).reshape(-1, 1, 2)
        # shift top to follow the marking curvature roughly: use straight band in BEV
        p = cv2.perspectiveTransform(poly, ld.Minv).astype(np.int32)
        cv2.fillPoly(over, [p], (60, 160, 60))
    return cv2.addWeighted(frame, 1.0, over, 0.45, 0)


def draw_hud(frame, lane, last_event, t, nveh, nfurn, show_lane=True):
    lines = [f"t={t:7.2f}s  vehicles={nveh}  furniture={nfurn}"]
    if not show_lane:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(frame, lines[0], (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return
    li = lane["lane_index"]
    lines.append("lane: " + (f"#{li} from left" if li else "unknown") +
                 ("" if lane["offset"] is None else f"   offset {lane['offset']:+.2f} lane-widths"))
    if last_event:
        lines.append(f"last lane change: {last_event['direction']} @ {last_event['time_s']:.1f}s")
    y = 22
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 18 + 22 * len(lines)), (0, 0, 0), -1)
    for s in lines:
        cv2.putText(frame, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22
    if lane["event"]:
        cv2.putText(frame, f"LANE CHANGE {lane['event']}", (frame.shape[1] // 2 - 140, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3, cv2.LINE_AA)


def draw_boxes(frame, dets):
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        c = COLORS[d["group"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        lab = f"{d['cls']} {d['conf']:.2f}" + (f" #{d['tid']}" if d["tid"] >= 0 else "")
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 4)), (x1 + tw + 2, y1), c, -1)
        cv2.putText(frame, lab, (x1 + 1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="outputs/drv1")
    ap.add_argument("--vehicle-model", default="yolov8m.pt")
    ap.add_argument("--furniture-model", default="yolov8s-worldv2.pt", help="'none' = COCO furniture only")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--furniture-conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=736)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--det-stride", type=int, default=1, help="run detectors every N frames")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0, help="seconds (0 = all)")
    # lane geometry (defaults calibrated for the 720x576 VBOX camera)
    ap.add_argument("--vp", type=float, nargs=2, default=[352, 352], help="vanishing point x y (px)")
    ap.add_argument("--roi-top", type=int, default=392)
    ap.add_argument("--roi-bottom", type=int, default=505)
    ap.add_argument("--roi-half-width", type=int, default=560, help="half width of BEV at roi-bottom (px)")
    ap.add_argument("--detections-csv", default=None,
                    help="reuse detections.csv from an earlier run instead of running YOLO (lane re-runs)")
    ap.add_argument("--no-lanes", action="store_true",
                    help="detection only (e.g. the Raspberry video, which does not see lane markings)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--keep-mp4v", action="store_true", help="skip the H.264 re-encode (ffmpeg) of output videos")
    ap.add_argument("--debug", action="store_true", help="also write bird's-eye debug video")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(args.start * fps)
    n = total - f0 if args.duration <= 0 else min(total - f0, int(args.duration * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    device = pick_device(args.device)
    print(f"{W}x{H} @ {fps:.2f} fps, frames {f0}..{f0 + n - 1}, device={device}")

    cached = None
    if args.detections_csv:
        cached = {}
        with open(args.detections_csv) as f:
            for r in csv.DictReader(f):
                cached.setdefault(int(r["frame"]), []).append(dict(
                    group=r["group"], cls=r["class"], conf=float(r["conf"]), tid=int(r["track_id"]),
                    src=r["source"], box=[float(r[k]) for k in ("x1", "y1", "x2", "y2")]))
        det = lambda fr, fi: cached.get(fi, [])
        print(f"reusing detections from {args.detections_csv}")
    else:
        yolo = Detector(args.vehicle_model, args.furniture_model, args.conf, args.furniture_conf,
                        args.imgsz, device, args.tracker)
        det = lambda fr, fi: yolo(fr)
    ld = LaneDetector(W, H, args.vp, args.roi_top, args.roi_bottom, args.roi_half_width)
    lt = LaneTracker(ld.ego_x, ld.bw, fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = None if args.no_video else cv2.VideoWriter(os.path.join(args.out, "annotated.mp4"), fourcc, fps, (W, H))
    vdbg = cv2.VideoWriter(os.path.join(args.out, "bev_debug.mp4"), fourcc, fps, (ld.bw * 2, ld.bh)) if args.debug else None

    fdet = open(os.path.join(args.out, "detections.csv"), "w", newline="")
    wdet = csv.writer(fdet)
    wdet.writerow(["frame", "time_s", "group", "class", "conf", "track_id", "source", "x1", "y1", "x2", "y2"])
    flane = open(os.devnull if args.no_lanes else os.path.join(args.out, "lane_log.csv"), "w", newline="")
    wlane = csv.writer(flane)
    wlane.writerow(["frame", "time_s", "lane_index_from_left", "offset_lane_widths", "left_marking_x_bev",
                    "right_marking_x_bev", "left_is_solid", "right_is_solid", "n_markings", "event"])

    uniq = {"vehicle": {}, "furniture": {}}
    dets, last_event = [], None
    t0 = time.time()
    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            n = k
            break
        fi = f0 + k
        ts = fi / fps
        if k % args.det_stride == 0:
            dets = det(frame, fi)
            for d in dets:
                wdet.writerow([fi, f"{ts:.3f}", d["group"], d["cls"], f"{d['conf']:.3f}", d["tid"], d["src"],
                               *[f"{v:.1f}" for v in d["box"]]])
                if d["tid"] >= 0:
                    uniq[d["group"]].setdefault((d["src"], d["tid"]), Counter())[d["cls"]] += 1
        if args.no_lanes:
            marks, lane = [], dict(L=None, R=None, offset=None, lane_index=None, event=None, n_marks=0,
                                   left_solid=False, right_solid=False)
        else:
            bev, m = ld.mask(frame)
            marks = ld.find_markings(m)
            lane = lt.update(marks, fi)
        if lane["event"]:
            last_event = lt.events[-1]
            print(f"  lane change {lane['event']:5s} at {ts:8.2f}s (frame {fi})")
        wlane.writerow([fi, f"{ts:.3f}", lane["lane_index"] or "",
                        "" if lane["offset"] is None else f"{lane['offset']:.3f}",
                        "" if lane["L"] is None else f"{lane['L']:.1f}",
                        "" if lane["R"] is None else f"{lane['R']:.1f}",
                        int(lane["left_solid"]), int(lane["right_solid"]), lane["n_marks"], lane["event"] or ""])
        if vw is not None:
            out = draw_lane_overlay(frame, lane, marks, ld)
            draw_boxes(out, dets)
            draw_hud(out, lane, last_event, ts, sum(d["group"] == "vehicle" for d in dets),
                     sum(d["group"] == "furniture" for d in dets), show_lane=not args.no_lanes)
            vw.write(out)
        if vdbg is not None:
            dbg = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
            for mk in marks:
                ys = np.linspace(0, ld.bh - 1, 30)
                cv2.polylines(dbg, [np.c_[np.polyval(mk["fit"], ys), ys].astype(np.int32)], False,
                              (0, 255, 0) if mk["solid"] else (0, 255, 255), 2)
            cv2.line(dbg, (int(ld.ego_x), 0), (int(ld.ego_x), ld.bh), (0, 0, 255), 1)
            vdbg.write(np.hstack([bev, dbg]))
        if k and k % 500 == 0:
            el = time.time() - t0
            print(f"  {k}/{n} frames  {k / el:.1f} fps  eta {(n - k) / (k / el) / 60:.1f} min")
    cap.release()
    for v in (vw, vdbg):
        if v is not None:
            v.release()
    fdet.close(); flane.close()
    if not args.keep_mp4v:
        for name in ("annotated.mp4", "bev_debug.mp4"):
            to_h264(os.path.join(args.out, name))

    with open(os.devnull if args.no_lanes else os.path.join(args.out, "lane_events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "timestamp", "direction", "from_lane", "to_lane", "method"])
        for e in lt.events:
            s = e["time_s"]
            w.writerow([e["frame"], f"{s:.2f}", f"{int(s // 60):02d}:{s % 60:05.2f}", e["direction"],
                        e["from_lane"] or "", e["to_lane"] or "", e["method"]])

    def uniq_counts(g):
        c = Counter()
        for cnt in uniq[g].values():
            if sum(cnt.values()) >= 3:        # ignore tracks seen in < 3 detections
                c[cnt.most_common(1)[0][0]] += 1
        return dict(c)

    summary = dict(input=os.path.abspath(args.input), frames=n, fps=fps, start_frame=f0,
                   device=device,
                   vehicle_model=args.vehicle_model if not args.detections_csv else f"reused from {args.detections_csv}",
                   furniture_model=args.furniture_model if not args.detections_csv else f"reused from {args.detections_csv}",
                   det_stride=args.det_stride, processing_s=round(time.time() - t0, 1),
                   unique_tracked_vehicles=uniq_counts("vehicle"),
                   unique_tracked_furniture=uniq_counts("furniture"),
                   lane_changes=len(lt.events),
                   lane_changes_left=sum(e["direction"] == "LEFT" for e in lt.events),
                   lane_changes_right=sum(e["direction"] == "RIGHT" for e in lt.events),
                   lane_geometry=dict(vp=args.vp, roi_top=args.roi_top, roi_bottom=args.roi_bottom,
                                      roi_half_width=args.roi_half_width))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

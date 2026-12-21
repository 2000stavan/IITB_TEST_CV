#!/usr/bin/env python3
"""
Task 2 - Raspberry Pi camera: rotate -> stabilise -> quantify stability.

Pipeline
--------
1. Rotate every frame (90 / 180 / 270 degrees, or none).
2. Estimate frame-to-frame camera motion (dx, dy, d_angle, d_scale) with either
     * "flow": Shi-Tomasi corners + pyramidal Lucas-Kanade optical flow, or
     * "orb" : ORB keypoints + brute-force Hamming matching,
   followed by a RANSAC similarity fit (cv2.estimateAffinePartial2D).
3. Integrate the motion into a camera trajectory, smooth it with a Gaussian
   low-pass filter, and warp every frame by (smoothed - raw) so only the
   high-frequency shake is removed (intentional motion such as turns is kept).
   A small fixed zoom hides the black borders created by the warp.
4. Measure stability on the rotated-but-unstabilised video and on the
   stabilised video with the *same* procedure:
     * mean inter-frame displacement  - mean |optical-flow| of tracked corners
                                        between consecutive frames (px)
     * global-motion jitter           - std of frame-to-frame dx, dy, d_angle
     * corner-trajectory variance     - corners are tracked through windows of
                                        N frames; each track is detrended with
                                        a moving average and the variance of
                                        the residual (shake) is averaged (px^2)
   Results are written to JSON/CSV and plotted.

Usage
-----
    python raspberry_stabilize.py --input data/Raspberry_Cam/Video_20FPS_CAM2_Rec_005.mp4 \
        --rotate 180 --out outputs/raspberry
Run with -h for all options (frame range, method, smoothing radius, ...).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

ROTATIONS = {
    "0": None,
    "90": cv2.ROTATE_90_CLOCKWISE,
    "180": cv2.ROTATE_180,
    "270": cv2.ROTATE_90_COUNTERCLOCKWISE,
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def read_frame_log(path):
    """Parse 'Frame_N = HH:MM:SS:cc' lines (Raspberry recorder log) -> seconds since first frame."""
    import re
    ts = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\s*Frame_(\d+)\s*=\s*(\d+):(\d+):(\d+)[:.](\d+)", line)
            if m:
                i, h, mi, s, cs = map(int, m.groups())
                ts[i] = h * 3600 + mi * 60 + s + cs / 10 ** len(m.group(5))
    t = np.array([ts[i] for i in sorted(ts)])
    return t - t[0]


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


def correction_matrix(c4, cx, cy):
    """3x3 similarity: rotate/scale about (cx, cy) by (da, dls), then translate by (dx, dy)."""
    dx, dy, da, dls = c4
    sc_ = np.exp(dls)
    c, si = sc_ * np.cos(da), sc_ * np.sin(da)
    return np.array([[c, -si, cx - c * cx + si * cy + dx],
                     [si, c, cy - si * cx - c * cy + dy],
                     [0, 0, 1]])


def max_valid_fraction(c4, Z, W, H, iters=20):
    """Largest k in [0,1] such that warping by Z @ correction(k * c4) leaves no
    empty (black) pixels: all output corners must map back inside the source frame."""
    corners = np.array([[0, 0, 1], [W - 1, 0, 1], [W - 1, H - 1, 1], [0, H - 1, 1]], float).T

    def ok(k):
        src = np.linalg.inv(Z @ correction_matrix(k * c4, W / 2, H / 2)) @ corners
        return (src[0] >= 0).all() and (src[0] <= W - 1).all() and (src[1] >= 0).all() and (src[1] <= H - 1).all()

    if ok(1.0):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def rotate(frame, code):
    return frame if code is None else cv2.rotate(frame, code)


def to_gray_small(frame, scale):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return g


def gaussian_smooth(x, sigma):
    """Gaussian low-pass along axis 0 with reflect padding (works on (N,k))."""
    if sigma <= 0:
        return x.copy()
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((r, r), (0, 0)), mode="reflect")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], 1)


def moving_average(x, radius):
    k = np.ones(2 * radius + 1) / (2 * radius + 1)
    pad = np.pad(x, ((radius, radius), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], 1)


FEATURE_PARAMS = dict(maxCorners=400, qualityLevel=0.01, minDistance=20, blockSize=7)
LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def track_corners(prev_g, cur_g, mask=None):
    """Return matched (prev_pts, cur_pts) using Shi-Tomasi + LK (forward-backward checked)."""
    p0 = cv2.goodFeaturesToTrack(prev_g, mask=mask, **FEATURE_PARAMS)
    if p0 is None or len(p0) < 8:
        return None, None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, cur_g, p0, None, **LK_PARAMS)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(cur_g, prev_g, p1, None, **LK_PARAMS)
    fb = np.linalg.norm(p0 - p0r, axis=2).ravel()
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
    return p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)


class OrbMatcher:
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=1500, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def match(self, prev_g, cur_g, mask=None):
        k0, d0 = self.orb.detectAndCompute(prev_g, mask)
        k1, d1 = self.orb.detectAndCompute(cur_g, mask)
        if d0 is None or d1 is None or len(k0) < 8 or len(k1) < 8:
            return None, None
        m = sorted(self.bf.match(d0, d1), key=lambda x: x.distance)[:500]
        p0 = np.float32([k0[x.queryIdx].pt for x in m])
        p1 = np.float32([k1[x.trainIdx].pt for x in m])
        return p0, p1


def similarity_from_points(p0, p1, center=(0.0, 0.0)):
    """
    RANSAC similarity p0 -> p1 expressed about `center` (the image centre), so that
    zoom / roll do not leak into the translation term (forward driving produces a
    zoom about the focus of expansion; fitted about the top-left corner it would
    look like a large drifting translation).  Returns (dx, dy, da, ds, inliers).
    """
    if p0 is None or len(p0) < 8:
        return None
    c = np.float32(center)
    M, inl = cv2.estimateAffinePartial2D(p0 - c, p1 - c, method=cv2.RANSAC,
                                         ransacReprojThreshold=2.0, maxIters=2000,
                                         confidence=0.995)
    if M is None:
        return None
    dx, dy = M[0, 2], M[1, 2]
    da = np.arctan2(M[1, 0], M[0, 0])
    ds = np.hypot(M[0, 0], M[1, 0])
    return dx, dy, da, ds, int(inl.sum())


def static_mask(shape, top_frac, bottom_frac):
    """Mask out a band (e.g. a bonnet/dashboard that moves with the camera)."""
    h, w = shape
    m = np.full((h, w), 255, np.uint8)
    if top_frac > 0:
        m[: int(h * top_frac)] = 0
    if bottom_frac > 0:
        m[h - int(h * bottom_frac):] = 0
    return m


# --------------------------------------------------------------------------- #
# Stability metrics (identical procedure for "before" and "after")
# --------------------------------------------------------------------------- #
class StabilityMeter:
    """
    Feed grayscale frames one by one.  Collects
      * per-frame mean corner displacement and global (dx, dy, da),
      * corner trajectories over windows of `win` frames -> detrended variance.
    """

    def __init__(self, win=30, detrend_radius=5, mask=None, center=(0.0, 0.0)):
        self.win, self.rad, self.mask, self.center = win, detrend_radius, mask, center
        self.prev = None
        self.disp, self.gmot = [], []
        self.tracks = None          # (n_pts, t, 2) for current window
        self.track_var = []         # per-window mean detrended variance (per corner)
        self.common_var = []        # per-window variance of the median (common-mode) residual
        self.t_in_win = 0

    def _close_window(self):
        if self.tracks is None:
            return
        tr = np.stack(self.tracks, 1)                       # (n, t, 2)
        alive = self.alive
        tr = tr[alive]
        if len(tr) >= 10 and tr.shape[1] > 2 * self.rad + 2:
            res = np.stack([t - moving_average(t, self.rad) for t in tr])   # high-frequency part (n,t,2)
            self.track_var.append(float(res.var(1).sum(-1).mean()))         # var_x + var_y, mean over corners
            # camera shake moves every corner together; leaf flutter / parallax / LK noise do not.
            common = np.median(res, axis=0)                                 # (t,2)
            self.common_var.append(float(common.var(0).sum()))
        self.tracks = None

    def update(self, g):
        if self.prev is not None:
            p0, p1 = track_corners(self.prev, g, self.mask)
            if p0 is not None and len(p0):
                self.disp.append(float(np.linalg.norm(p1 - p0, axis=1).mean()))
                s = similarity_from_points(p0, p1, self.center)
                if s is not None:
                    self.gmot.append(s[:3])
            # trajectory window
            if self.tracks is not None:
                last = self.tracks[-1].reshape(-1, 1, 2).astype(np.float32)
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, last, None, **LK_PARAMS)
                self.alive &= st.ravel() == 1
                self.tracks.append(nxt.reshape(-1, 2))
                self.t_in_win += 1
                if self.t_in_win >= self.win:
                    self._close_window()
        if self.tracks is None:
            p = cv2.goodFeaturesToTrack(g, mask=self.mask, **FEATURE_PARAMS)
            if p is not None and len(p) >= 10:
                self.tracks = [p.reshape(-1, 2)]
                self.alive = np.ones(len(p), bool)
                self.t_in_win = 0
        self.prev = g

    def summary(self):
        self._close_window()
        g = np.array(self.gmot) if self.gmot else np.zeros((1, 3))
        d = np.array(self.disp) if self.disp else np.zeros(1)
        # high-frequency jitter: inter-frame global motion minus its local average
        hf = g[:, :2] - moving_average(g[:, :2], 5) if len(g) > 11 else g[:, :2]
        return {
            "frames_measured": len(self.disp) + 1,
            "mean_interframe_displacement_px": float(d.mean()),
            "median_interframe_displacement_px": float(np.median(d)),
            "std_dx_px": float(g[:, 0].std()),
            "std_dy_px": float(g[:, 1].std()),
            "std_dtheta_deg": float(np.degrees(g[:, 2]).std()),
            "mean_abs_dx_px": float(np.abs(g[:, 0]).mean()),
            "mean_abs_dy_px": float(np.abs(g[:, 1]).mean()),
            "mean_abs_dtheta_deg": float(np.abs(np.degrees(g[:, 2])).mean()),
            "jitter_displacement_px": float(np.linalg.norm(hf, axis=1).mean()),
            "corner_trajectory_variance_px2": float(np.mean(self.track_var)) if self.track_var else float("nan"),
            "common_mode_trajectory_variance_px2": float(np.mean(self.common_var)) if self.common_var else float("nan"),
            "n_trajectory_windows": len(self.track_var),
        }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="outputs/raspberry")
    ap.add_argument("--rotate", default="180", choices=list(ROTATIONS), help="clockwise degrees")
    ap.add_argument("--method", default="flow", choices=["flow", "orb"])
    ap.add_argument("--start", type=float, default=0.0, help="start time (s)")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds to process (0 = all)")
    ap.add_argument("--analysis-width", type=int, default=640, help="width used for motion estimation")
    ap.add_argument("--output-width", type=int, default=1280, help="width of written videos (0 = native)")
    ap.add_argument("--sigma", type=float, default=15.0, help="Gaussian smoothing sigma (frames)")
    ap.add_argument("--crop", type=float, default=0.08, help="zoom fraction to hide borders")
    ap.add_argument("--mask-top", type=float, default=0.0, help="ignore this top fraction for features")
    ap.add_argument("--mask-bottom", type=float, default=0.0, help="ignore this bottom fraction (e.g. bonnet)")
    ap.add_argument("--no-compare", action="store_true", help="skip side-by-side video")
    ap.add_argument("--keep-mp4v", action="store_true", help="skip the H.264 re-encode (ffmpeg) of output videos")
    ap.add_argument("--frame-log", default=None,
                    help="recorder timestamp log (Frames_*.txt): real capture times for plots/CSV, dropped-frame report")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rot = ROTATIONS[args.rotate]
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(args.start * fps)
    n = n_total - f0 if args.duration <= 0 else min(int(args.duration * fps), n_total - f0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("no frames")
    frame = rotate(frame, rot)
    H, W = frame.shape[:2]
    sc = args.analysis_width / W
    print(f"input {W}x{H} (after rotation) @ {fps:.2f} fps, processing {n} frames from #{f0}")

    # ---------------- pass 1: motion estimation + 'before' metrics --------- #
    t0 = time.time()
    prev_g = to_gray_small(frame, sc)
    mask = static_mask(prev_g.shape, args.mask_top, args.mask_bottom)
    if args.mask_top == 0 and args.mask_bottom == 0:
        mask = None
    orb = OrbMatcher() if args.method == "orb" else None
    ctr = (prev_g.shape[1] / 2.0, prev_g.shape[0] / 2.0)
    before = StabilityMeter(mask=mask, center=ctr)
    before.update(prev_g)
    motion = [(0.0, 0.0, 0.0, 1.0)]
    inliers = [0]
    for i in range(1, n):
        ok, frame = cap.read()
        if not ok:
            n = i
            break
        g = to_gray_small(rotate(frame, rot), sc)
        before.update(g)
        p0, p1 = orb.match(prev_g, g, mask) if orb else track_corners(prev_g, g, mask)
        s = similarity_from_points(p0, p1, ctr)
        if s is None:                         # tracking failure -> assume no motion
            motion.append((0.0, 0.0, 0.0, 1.0)); inliers.append(0)
        else:
            dx, dy, da, ds, ni = s
            motion.append((dx / sc, dy / sc, da, ds)); inliers.append(ni)
        prev_g = g
        if i % 500 == 0:
            print(f"  pass1 {i}/{n}  {i / (time.time() - t0):.1f} fps")
    motion = np.array(motion)
    print(f"pass1 done in {time.time() - t0:.0f}s")

    # trajectory (x, y, angle, log-scale) and smoothing
    traj = np.cumsum(np.c_[motion[:, :3], np.log(motion[:, 3])], axis=0)
    smooth = gaussian_smooth(traj, args.sigma)
    corr = smooth - traj                                # what to add to each frame

    # Keep the crop window inside the real image: where the needed correction is larger
    # than the crop margin (big jolts), scale it down just enough to avoid black borders.
    # The per-frame limit is min-filtered then smoothed so the clamping eases in and out.
    zoom = 1.0 / (1.0 - 2 * args.crop) if args.crop > 0 else 1.0
    cx, cy = W / 2, H / 2
    Z = np.array([[zoom, 0, cx * (1 - zoom)], [0, zoom, cy * (1 - zoom)], [0, 0, 1]])
    k_raw = np.array([max_valid_fraction(c, Z, W, H) for c in corr])
    r = max(1, int(2 * args.sigma))
    k_min = np.array([k_raw[max(0, i - r):i + r + 1].min() for i in range(len(k_raw))])
    k = np.minimum(gaussian_smooth(k_min[:, None], args.sigma / 2)[:, 0], k_raw)
    corr = corr * k[:, None]
    print(f"border clamp: {np.mean(k < 0.999) * 100:.1f}% of frames use a reduced correction (min factor {k.min():.2f})")

    # ---------------- pass 2: warp + write + 'after' metrics ---------------- #
    out_w = args.output_width or W
    out_h = int(round(H * out_w / W / 2) * 2)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw_stab = cv2.VideoWriter(os.path.join(args.out, "stabilized.mp4"), fourcc, fps, (out_w, out_h))
    vw_rot = cv2.VideoWriter(os.path.join(args.out, "rotated.mp4"), fourcc, fps, (out_w, out_h))
    vw_cmp = None if args.no_compare else cv2.VideoWriter(
        os.path.join(args.out, "compare_side_by_side.mp4"), fourcc, fps, (out_w, out_h // 2))
    after = StabilityMeter(mask=mask, center=ctr)
    before_crop = StabilityMeter(mask=mask, center=ctr)  # same zoom, no stabilisation -> fair comparison
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    t0 = time.time()
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        frame = rotate(frame, rot)
        M = (Z @ correction_matrix(corr[i], cx, cy))[:2]
        stab = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        rot_z = cv2.warpAffine(frame, Z[:2], (W, H), flags=cv2.INTER_LINEAR)
        after.update(to_gray_small(stab, sc))
        before_crop.update(to_gray_small(rot_z, sc))
        a = cv2.resize(rot_z, (out_w, out_h), interpolation=cv2.INTER_AREA)
        b = cv2.resize(stab, (out_w, out_h), interpolation=cv2.INTER_AREA)
        vw_rot.write(a)
        vw_stab.write(b)
        if vw_cmp is not None:
            hw, hh = out_w // 2, out_h // 2
            cmp_ = np.hstack([cv2.resize(a, (hw, hh)), cv2.resize(b, (hw, hh))])
            cv2.putText(cmp_, "original (rotated)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(cmp_, "stabilized", (hw + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            vw_cmp.write(cmp_)
        if i % 500 == 0 and i:
            print(f"  pass2 {i}/{n}  {i / (time.time() - t0):.1f} fps")
    for v in (vw_stab, vw_rot, vw_cmp):
        if v is not None:
            v.release()
    cap.release()
    print(f"pass2 done in {time.time() - t0:.0f}s")
    if not args.keep_mp4v:
        for name in ("stabilized.mp4", "rotated.mp4", "compare_side_by_side.mp4"):
            to_h264(os.path.join(args.out, name))

    # ---------------- report ------------------------------------------------ #
    rb, ra = before_crop.summary(), after.summary()
    rb_full = before.summary()
    keys = ["mean_interframe_displacement_px", "jitter_displacement_px", "std_dx_px", "std_dy_px",
            "std_dtheta_deg", "corner_trajectory_variance_px2", "common_mode_trajectory_variance_px2"]
    improvement = {k: (1 - ra[k] / rb[k]) * 100 if rb[k] else float("nan") for k in keys}
    report = {
        "input": os.path.abspath(args.input),
        "rotation_deg_cw": int(args.rotate),
        "method": args.method,
        "frames": n, "fps": fps, "start_frame": f0,
        "analysis_resolution": [int(round(W * sc)), int(round(H * sc))],
        "smoothing_sigma_frames": args.sigma, "crop": args.crop,
        "border_clamp": {"frames_with_reduced_correction_percent": float(np.mean(k < 0.999) * 100),
                         "min_correction_factor": float(k.min())},
        "note": "displacements are in analysis-resolution pixels; 'before' uses the same "
                "centre zoom as 'after' so both are measured on identical fields of view.",
        "before": rb, "after": ra,
        "before_uncropped": rb_full,
        "reduction_percent": improvement,
    }
    t_real = None
    if args.frame_log:
        tl = read_frame_log(args.frame_log)
        if len(tl) >= f0 + n:
            t_real = tl[f0:f0 + n]
            dt = np.diff(t_real)
            gaps = np.nonzero(dt > 1.8 / fps)[0]
            report["frame_log"] = {
                "file": os.path.abspath(args.frame_log), "entries": int(len(tl)),
                "matches_video_frame_count": bool(len(tl) == n_total),
                "capture_duration_s": float(t_real[-1] - t_real[0]),
                "mean_capture_fps": float((len(t_real) - 1) / (t_real[-1] - t_real[0])),
                "interval_s": {"median": float(np.median(dt)), "min": float(dt.min()), "max": float(dt.max())},
                "dropped_frame_gaps": [{"after_frame": int(f0 + g), "time_s": float(t_real[g]),
                                        "gap_s": float(dt[g])} for g in gaps],
            }
        else:
            print(f"[warn] frame log has {len(tl)} entries < {f0 + n} frames; ignored")
    with open(os.path.join(args.out, "stability_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    tcol = t_real[:len(traj)] if t_real is not None else (np.arange(len(traj)) + f0) / fps
    np.savetxt(os.path.join(args.out, "trajectory.csv"),
               np.c_[np.arange(len(traj)) + f0, tcol, motion, traj, smooth],
               delimiter=",", fmt="%.6f",
               header="frame,time_s,dx,dy,da,ds,x,y,a,logs,x_s,y_s,a_s,logs_s", comments="")

    # plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = tcol
        fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        for k, (lab, unit, mul) in enumerate([("x", "px", 1), ("y", "px", 1), ("angle", "deg", 180 / np.pi)]):
            ax[k].plot(t, traj[:, k] * mul, lw=0.7, label="raw camera trajectory")
            ax[k].plot(t, smooth[:, k] * mul, lw=1.4, label="smoothed (kept)")
            ax[k].set_ylabel(f"{lab} [{unit}]")
        ax[0].legend(); ax[-1].set_xlabel("time [s]")
        fig.suptitle("Raspberry cam - cumulative camera motion")
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "trajectory.png"), dpi=120); plt.close(fig)

        fig, ax = plt.subplots(1, 1, figsize=(12, 4))
        db, da_ = np.array(before_crop.disp), np.array(after.disp)
        ax.plot(db, lw=0.6, label=f"before  mean={db.mean():.2f}px")
        ax.plot(da_, lw=0.6, label=f"after   mean={da_.mean():.2f}px")
        ax.set_xlabel("frame"); ax.set_ylabel("mean corner displacement [px]")
        ax.legend(); fig.tight_layout()
        fig.savefig(os.path.join(args.out, "interframe_displacement.png"), dpi=120); plt.close(fig)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)

    print("\n=== stability (analysis px) ===")
    print(f"{'metric':38s}{'before':>12s}{'after':>12s}{'reduction':>12s}")
    for k in keys:
        print(f"{k:38s}{rb[k]:12.3f}{ra[k]:12.3f}{improvement[k]:11.1f}%")
    print(f"\noutputs in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()

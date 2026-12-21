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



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


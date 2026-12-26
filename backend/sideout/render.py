"""Debug / preview renders: court overlay on the video frame and top-down views."""
from __future__ import annotations

import cv2
import numpy as np

from .court import COURT_L, COURT_LINES, COURT_W, Homography, project_court_lines

LINE_COLOR = (60, 220, 255)     # BGR amber
KP_COLOR = (255, 80, 200)


def draw_court_overlay(img: np.ndarray, h: Homography, label: str | None = None) -> np.ndarray:
    """Draw the projected court model + keypoints onto a copy of `img`."""
    out = img.copy()
    for name, poly in project_court_lines(h).items():
        cv2.polylines(out, [poly.astype(np.int32)], False, LINE_COLOR, 2, cv2.LINE_AA)
    for name, (x, y) in h.image_points.items():
        cv2.circle(out, (int(round(x)), int(round(y))), 5, KP_COLOR, -1, cv2.LINE_AA)
        cv2.putText(out, name, (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    KP_COLOR, 1, cv2.LINE_AA)
    if label:
        cv2.rectangle(out, (8, out.shape[0] - 34), (8 + 9 * len(label), out.shape[0] - 8),
                      (0, 0, 0), -1)
        cv2.putText(out, label, (14, out.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def topdown_transform(h: Homography, px_per_m: float = 30.0, margin_m: float = 3.0):
    """Image→top-down-canvas matrix and canvas size (court + free-zone margin)."""
    S = np.array([[px_per_m, 0, margin_m * px_per_m],
                  [0, px_per_m, margin_m * px_per_m],
                  [0, 0, 1]], dtype=np.float64)
    size = (int((COURT_W + 2 * margin_m) * px_per_m), int((COURT_L + 2 * margin_m) * px_per_m))
    return S @ h.H, S, size


def warp_topdown(img: np.ndarray, h: Homography, px_per_m: float = 30.0,
                 margin_m: float = 3.0) -> np.ndarray:
    """Bird's-eye warp of the camera frame with the court model drawn on top.

    If the homography is right, the painted lines in the warped image sit
    exactly under the drawn model lines — the quickest visual sanity check.
    """
    M, S, size = topdown_transform(h, px_per_m, margin_m)
    out = cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR)
    for a, b in COURT_LINES.values():
        pa = (S @ [a[0], a[1], 1])[:2].astype(int)
        pb = (S @ [b[0], b[1], 1])[:2].astype(int)
        cv2.line(out, tuple(pa), tuple(pb), LINE_COLOR, 1, cv2.LINE_AA)
    return out

"""Volleyball court model and camera↔court homography.

Court coordinate system (metres, top-down), used everywhere in SIDEOUT:

        x=0                    x=9
  y=0   +----------------------+   far end line   (side away from the camera)
        |                      |
  y=6   +----------------------+   far attack line (3 m line)
        |                      |
  y=9   +======================+   centre line / net
        |                      |
  y=12  +----------------------+   near attack line
        |                      |
  y=18  +----------------------+   near end line  (side closest to the camera)

x runs left→right *as seen from the camera*, so the overhead view is the camera
view "flattened": far court on top, near court at the bottom.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

COURT_W = 9.0   # sideline-to-sideline, metres
COURT_L = 18.0  # end line to end line, metres
NET_Y = 9.0
ATTACK_FAR_Y = 6.0
ATTACK_NEAR_Y = 12.0

# Named court keypoints a user can click (or the detector can find).
# Any 4+ non-collinear points are enough for a homography.
KEYPOINTS: dict[str, tuple[float, float]] = {
    "far_left": (0.0, 0.0),
    "far_right": (COURT_W, 0.0),
    "far_attack_left": (0.0, ATTACK_FAR_Y),
    "far_attack_right": (COURT_W, ATTACK_FAR_Y),
    "center_left": (0.0, NET_Y),
    "center_right": (COURT_W, NET_Y),
    "near_attack_left": (0.0, ATTACK_NEAR_Y),
    "near_attack_right": (COURT_W, ATTACK_NEAR_Y),
    "near_left": (0.0, COURT_L),
    "near_right": (COURT_W, COURT_L),
}
CORNER_NAMES = ["far_left", "far_right", "near_right", "near_left"]

# Painted lines as (start, end) segments in court metres.
COURT_LINES: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "far_end": ((0, 0), (COURT_W, 0)),
    "near_end": ((0, COURT_L), (COURT_W, COURT_L)),
    "left_side": ((0, 0), (0, COURT_L)),
    "right_side": ((COURT_W, 0), (COURT_W, COURT_L)),
    "center": ((0, NET_Y), (COURT_W, NET_Y)),
    "far_attack": ((0, ATTACK_FAR_Y), (COURT_W, ATTACK_FAR_Y)),
    "near_attack": ((0, ATTACK_NEAR_Y), (COURT_W, ATTACK_NEAR_Y)),
}


def court_side(y: float) -> str:
    """Which half a court point is on: 'far' (y < 9) or 'near'."""
    return "far" if y < NET_Y else "near"


def is_in_court(x: float, y: float, margin: float = 0.0) -> bool:
    """True if (x, y) is inside the 9x18 court; lines count as in (FIVB rule)."""
    return -margin <= x <= COURT_W + margin and -margin <= y <= COURT_L + margin


@dataclass
class Homography:
    """Image(px) → court(m) mapping, plus the points that produced it.

    `H` maps homogeneous image pixels to court metres. `confidence` is in [0, 1]
    (for auto detection: how well the projected court lines match the image;
    for manual calibration: derived from reprojection error).
    """

    H: np.ndarray
    image_points: dict[str, tuple[float, float]] = field(default_factory=dict)
    source: str = "auto"          # "auto" | "manual"
    confidence: float = 0.0
    reprojection_error_px: float = 0.0

    @property
    def H_inv(self) -> np.ndarray:
        return np.linalg.inv(self.H)

    def image_to_court(self, pts) -> np.ndarray:
        """(N,2) image px → (N,2) court metres."""
        return _apply(self.H, pts)

    def court_to_image(self, pts) -> np.ndarray:
        """(N,2) court metres → (N,2) image px."""
        return _apply(self.H_inv, pts)

    def to_dict(self) -> dict:
        return {
            "H": self.H.tolist(),
            "image_points": {k: [float(v[0]), float(v[1])] for k, v in self.image_points.items()},
            "source": self.source,
            "confidence": round(float(self.confidence), 4),
            "reprojection_error_px": round(float(self.reprojection_error_px), 3),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Homography":
        return cls(
            H=np.asarray(d["H"], dtype=np.float64),
            image_points={k: tuple(v) for k, v in d.get("image_points", {}).items()},
            source=d.get("source", "auto"),
            confidence=d.get("confidence", 0.0),
            reprojection_error_px=d.get("reprojection_error_px", 0.0),
        )


def _apply(M: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), M).reshape(-1, 2)


def homography_from_points(
    image_points: dict[str, tuple[float, float]], source: str = "manual"
) -> Homography:
    """Fit a homography from named keypoints (≥4, not all on one line).

    With exactly 4 points the fit is exact (error 0); with more we use a
    least-squares fit so clicking extra points averages out click noise.
    """
    names = [n for n in image_points if n in KEYPOINTS]
    if len(names) < 4:
        raise ValueError(f"need at least 4 known keypoints, got {len(names)}: {names}")
    img = np.array([image_points[n] for n in names], dtype=np.float64)
    crt = np.array([KEYPOINTS[n] for n in names], dtype=np.float64)
    if _degenerate(crt):
        raise ValueError("keypoints are collinear; pick points on both sidelines")
    H, _ = cv2.findHomography(img, crt, method=0)
    if H is None:
        raise ValueError("homography fit failed")
    H = H / H[2, 2]
    # Reprojection error measured in *image* pixels (what the user sees).
    reproj = _apply(np.linalg.inv(H), crt)
    err = float(np.sqrt(((reproj - img) ** 2).sum(axis=1)).mean())
    # 0 px → 1.0, 10 px → ~0.37. With exactly 4 points err is 0 by construction,
    # so we cap at 0.9: a 4-click calibration is unverified.
    conf = float(np.exp(-err / 10.0))
    if len(names) == 4:
        conf = min(conf, 0.9)
    return Homography(H=H, image_points={n: tuple(map(float, image_points[n])) for n in names},
                      source=source, confidence=conf, reprojection_error_px=err)


def _degenerate(court_pts: np.ndarray) -> bool:
    """True if all points lie on (nearly) one line."""
    c = court_pts - court_pts.mean(axis=0)
    s = np.linalg.svd(c, compute_uv=False)
    return s[-1] < 1e-6 * max(s[0], 1e-9)


def project_court_lines(h: Homography, samples: int = 40) -> dict[str, np.ndarray]:
    """Court lines as image-space polylines (sampled, so they stay correct if we
    later add lens-distortion correction)."""
    out = {}
    for name, (a, b) in COURT_LINES.items():
        t = np.linspace(0, 1, samples)[:, None]
        seg = np.asarray(a) * (1 - t) + np.asarray(b) * t
        out[name] = h.court_to_image(seg)
    return out


def foot_point(box_xyxy) -> tuple[float, float]:
    """Ground-contact point of a player bounding box (bottom-centre).

    Used from Phase 2 to project players onto the court.
    """
    x1, y1, x2, y2 = box_xyxy
    return ((x1 + x2) / 2.0, float(y2))

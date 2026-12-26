"""Full pinhole camera from the court homography (single view).

A floor homography is H⁻¹ ∝ K [r1 r2 t]. Assuming square pixels, no skew and
the principal point at the image centre (true for broadcast cameras to within
a few px), the orthonormality of r1, r2 gives the focal length; then R and t
follow. This lets us put the ball in 3D:

    world (metres): X across (0..9), Y along (0..18), Z = height ABOVE floor

Self-check: the net tape (2.43 m men / 2.24 m women) must project onto the
net in the image — reported as `net_check_px` by the court stage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray      # world → camera rotation (world Z is DOWN internally, see below)
    t: np.ndarray
    f: float

    # Internally the right-handed frame from (x right, y toward camera) has z
    # pointing *into* the floor, so height h is world z = -h.
    def project(self, X: np.ndarray) -> np.ndarray:
        """(N,3) world points (x, y, height) → (N,2) image px."""
        X = np.atleast_2d(np.asarray(X, float))
        P = np.stack([X[:, 0], X[:, 1], -X[:, 2]], 1)
        c = P @ self.R.T + self.t
        uv = c @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    @property
    def center(self) -> np.ndarray:
        """Camera position in world (x, y, height)."""
        C = -self.R.T @ self.t
        return np.array([C[0], C[1], -C[2]])

    def ray(self, uv) -> tuple[np.ndarray, np.ndarray]:
        """Viewing ray (origin, unit direction) in world (x, y, height)."""
        d = np.linalg.inv(self.K) @ np.array([uv[0], uv[1], 1.0])
        dw = self.R.T @ d
        dw = np.array([dw[0], dw[1], -dw[2]])
        return self.center, dw / np.linalg.norm(dw)

    def point_at_height(self, uv, height: float) -> np.ndarray:
        """Intersect the viewing ray through pixel uv with the plane Z=height."""
        o, d = self.ray(uv)
        s = (height - o[2]) / d[2]
        return o + s * d


def camera_from_homography(H_img_to_court: np.ndarray, width: int, height: int) -> Camera:
    G = np.linalg.inv(H_img_to_court)          # court → image
    cx, cy = width / 2.0, height / 2.0
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    A = T @ G                                   # principal point at origin
    a1, a2 = A[:, 0], A[:, 1]
    ests = []
    # orthogonality: (a1x a2x + a1y a2y)/f² + a1z a2z = 0
    if abs(a1[2] * a2[2]) > 1e-12:
        f2 = -(a1[0] * a2[0] + a1[1] * a2[1]) / (a1[2] * a2[2])
        if f2 > 0:
            ests.append(f2)
    # equal norms: (a1x²+a1y²)/f² + a1z² = (a2x²+a2y²)/f² + a2z²
    den = a2[2] ** 2 - a1[2] ** 2
    if abs(den) > 1e-12:
        f2 = ((a1[0] ** 2 + a1[1] ** 2) - (a2[0] ** 2 + a2[1] ** 2)) / den
        if f2 > 0:
            ests.append(f2)
    if not ests:
        f = 1.2 * width                         # fallback: ~45° horizontal FOV
    else:
        f = float(np.sqrt(np.median(ests)))
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    B = np.linalg.inv(K) @ G
    lam = 2.0 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
    r1, r2, t = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
    if t[2] < 0:                                 # court must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    R = np.stack([r1, r2, np.cross(r1, r2)], 1)
    U, _, Vt = np.linalg.svd(R)                  # nearest rotation
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    return Camera(K=K, R=R, t=t, f=f)

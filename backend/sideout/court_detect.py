"""Automatic court detection for a fixed end-line camera.

Pipeline (per camera view):

1. **Court surface mask** – the playing surface is one large, uniformly coloured
   region. We seed its colour from the lower-middle of the frame (an end-line
   camera always has the near court there) and keep pixels close to it in Lab.
2. **Sidelines + near end line** – fitted with RANSAC to the left/right/bottom
   boundary of that mask. These are the long, high-contrast edges.
3. **Far end line** – the far court is foreshortened and partly hidden by the
   net, so instead of finding it directly we *search* for the two far corners
   along the fitted sidelines and keep the hypothesis whose projected court
   model (far end, both attack lines, centre line) best overlaps the painted
   white-line mask.
4. **Refinement** – fit each model line to the white-line pixels near its
   projection, intersect neighbouring lines to get up to 10 keypoints, and
   re-fit the homography by least squares.

Players are removed beforehand by taking a per-pixel median over many frames
of the same camera view (`median_background`).

Everything here is classical CV: no model weights, runs in well under a second
per view on a laptop CPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .court import (COURT_LINES, KEYPOINTS, Homography, homography_from_points,
                    project_court_lines)

# ----------------------------------------------------------------------------
# Small geometry helpers. Image lines are stored as (a, b, c) with a*x+b*y+c=0,
# normalised so a²+b²=1.


def _line_through(p, q) -> np.ndarray:
    l = np.cross([p[0], p[1], 1.0], [q[0], q[1], 1.0])
    return l / np.hypot(l[0], l[1])


def _intersect(l1, l2):
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None
    return np.array([p[0] / p[2], p[1] / p[2]])


def _fit_line_tls(pts: np.ndarray) -> np.ndarray:
    """Total-least-squares line through points."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    n = vt[1]  # normal = direction of least variance
    return np.array([n[0], n[1], -n @ c])


def _ransac_line(pts: np.ndarray, thresh: float, iters: int = 400,
                 rng: np.random.Generator | None = None):
    """Robust line fit; returns (line, inlier_mask) or (None, None)."""
    if len(pts) < 10:
        return None, None
    rng = rng or np.random.default_rng(0)
    best_inl, best_n = None, 0
    for _ in range(iters):
        i, j = rng.choice(len(pts), 2, replace=False)
        if np.allclose(pts[i], pts[j]):
            continue
        l = _line_through(pts[i], pts[j])
        d = np.abs(pts @ l[:2] + l[2])
        inl = d < thresh
        n = int(inl.sum())
        if n > best_n:
            best_n, best_inl = n, inl
    if best_inl is None or best_n < 10:
        return None, None
    line = _fit_line_tls(pts[best_inl])
    inl = np.abs(pts @ line[:2] + line[2]) < thresh
    return _fit_line_tls(pts[inl]), inl


# ----------------------------------------------------------------------------
# Masks


def court_surface_mask(img: np.ndarray,
                       seed_ys=(0.50, 0.58, 0.66, 0.74, 0.82, 0.90),
                       tol: float = 18.0) -> tuple[np.ndarray, np.ndarray]:
    """Binary mask (uint8 0/255) of the playing surface + the main seed colour.

    Courts are often painted in several colours (VNL: lighter back zones,
    darker front zones). We drop seeds down the image centreline (an end-line
    camera looks straight down the court), grow a colour region from each and
    union them. Regions that span the full frame width are the free zone or
    the stands, not the court, and are skipped.
    """
    h, w = img.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    union = np.zeros((h, w), np.uint8)
    main_seed = None
    for sy in seed_ys:
        cx, cy = w // 2, int(sy * h)
        if union[cy, cx]:
            continue
        patch = lab[max(cy - 6, 0):cy + 6, cx - 6:cx + 6].reshape(-1, 3)
        seed = np.median(patch, axis=0)
        # Lightness varies with lighting/sheen → weight it down vs. chroma.
        d = np.sqrt(0.25 * (lab[..., 0] - seed[0]) ** 2 + ((lab[..., 1:] - seed[1:]) ** 2).sum(-1))
        m = (d < tol).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab_img, stats, _ = cv2.connectedComponentsWithStats(m)
        k = lab_img[cy, cx]
        if k == 0:
            continue
        x, y, bw, bh, area = stats[k]
        if area < 0.005 * h * w or (x <= 1 and x + bw >= w - 1):
            continue
        union |= (lab_img == k).astype(np.uint8) * 255
        if main_seed is None or sy == 0.74:
            main_seed = seed
    if not union.any():
        return union, np.zeros(3, np.float32)
    # Bridge the painted lines between colour zones, then keep the court blob.
    union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab_img, stats, _ = cv2.connectedComponentsWithStats(union)
    k = 1 + int(np.argmax(stats[1:, 4]))
    return _fill_holes((lab_img == k).astype(np.uint8) * 255), main_seed


def _fill_holes(m: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 255, thickness=cv2.FILLED)
    return out


def white_line_mask(img: np.ndarray, region: np.ndarray | None = None) -> np.ndarray:
    """Thin bright structures (painted lines) via a white top-hat on lightness.

    Interior lines (attack/centre) are much fainter than the crowd or the net,
    so the threshold is computed *inside the court region only* when given.
    """
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    if region is not None and region.any():
        reg = cv2.dilate(region, np.ones((25, 25), np.uint8)) > 0
        thr = max(8.0, float(np.percentile(th[reg], 93)))
        m = ((th > thr) & reg).astype(np.uint8) * 255
    else:
        _, m = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m[th < 12] = 0
    return m


def line_evidence_mask(img: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Union of painted-line pixels and colour edges inside the court.

    Many indoor courts paint the front zone a different colour, so the attack
    lines show up as colour boundaries even where the white paint is faint.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB)
    edges = np.zeros(img.shape[:2], np.uint8)
    for c in range(3):
        edges |= cv2.Canny(lab[..., c], 20, 50)
    reg = cv2.dilate(region, np.ones((25, 25), np.uint8)) > 0
    edges[~reg] = 0
    return white_line_mask(img, region) | edges


def median_background(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of frames from one static view → removes moving players."""
    stack = np.stack(frames[:60], axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


# ----------------------------------------------------------------------------
# Boundary fitting


@dataclass
class Boundary:
    left: np.ndarray
    right: np.ndarray
    near: np.ndarray
    top_y: float          # top-most row of the court mask (search limit)
    support: float        # fraction of boundary samples that were inliers


def fit_boundary(mask: np.ndarray) -> Boundary | None:
    """Fit left/right sidelines and near end line to the court-mask outline."""
    h, w = mask.shape
    rows = np.where(mask.any(axis=1))[0]
    if len(rows) < 50:
        return None
    y0, y1 = rows.min(), rows.max()
    left_pts, right_pts = [], []
    for y in range(y0, y1 + 1, 2):
        xs = np.flatnonzero(mask[y])
        if len(xs) < 20:
            continue
        if xs[0] > 2:
            left_pts.append((xs[0], y))
        if xs[-1] < w - 3:
            right_pts.append((xs[-1], y))
    left_pts, right_pts = np.array(left_pts, float), np.array(right_pts, float)
    L, li = _ransac_line(left_pts, 2.5)
    R, ri = _ransac_line(right_pts, 2.5)
    if L is None or R is None:
        return None
    # Near end line: bottom-most mask pixel per column, between the sidelines,
    # skipping the 10% next to each corner (rounded/occluded corners).
    yb = y1
    xl, xr = (-(L[1] * yb + L[2]) / L[0]), (-(R[1] * yb + R[2]) / R[0])
    near_pts = []
    for x in np.arange(xl + 0.1 * (xr - xl), xr - 0.1 * (xr - xl), 2):
        x = int(x)
        if not 0 <= x < w:
            continue
        ys = np.flatnonzero(mask[:, x])
        if len(ys) and ys[-1] < h - 3:
            near_pts.append((x, ys[-1]))
    N, ni = _ransac_line(np.array(near_pts, float), 2.5)
    if N is None:
        return None
    support = float(np.mean([li.mean(), ri.mean(), ni.mean()]))
    return Boundary(left=L, right=R, near=N, top_y=float(y0), support=support)


# ----------------------------------------------------------------------------
# Far-corner search + scoring

SCORED_LINES = ["far_end", "far_attack", "center", "near_attack"]


def _sample_points(H_inv_batch: np.ndarray, samples: int = 32):
    """Project the scored model lines for a batch of homographies.

    H_inv_batch: (B,3,3) court→image. Returns (B, len(SCORED_LINES), samples, 2).
    """
    t = np.linspace(0.08, 0.92, samples)  # skip the ends (corners/posts)
    segs = []
    for name in SCORED_LINES:
        (ax, ay), (bx, by) = COURT_LINES[name]
        segs.append(np.stack([ax + (bx - ax) * t, ay + (by - ay) * t, np.ones_like(t)], -1))
    P = np.stack(segs)                                   # (Lines, S, 3)
    proj = np.einsum("bij,lsj->blsi", H_inv_batch, P)    # (B, Lines, S, 3)
    return proj[..., :2] / proj[..., 2:3]


def _score(lines_mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Fraction of projected points landing on line pixels, per line. (B, Lines)"""
    h, w = lines_mask.shape
    x = np.round(pts[..., 0]).astype(int)
    y = np.round(pts[..., 1]).astype(int)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    hit = np.zeros(x.shape, bool)
    hit[inside] = lines_mask[y[inside], x[inside]] > 0
    return hit.mean(axis=-1)


# The net hides most of the centre line and the far court is tiny, so weight
# the lines by how reliably they are visible from an end-line camera.
LINE_WEIGHTS = np.array([1.0, 1.0, 0.5, 1.5])


def _point_on(line, y):
    """Point on a (near-vertical) image line at row y."""
    a, b, c = line
    return np.array([-(b * y + c) / a, y])


def search_far_corners(boundary: Boundary, lines_mask: np.ndarray):
    """Grid-search the far corners along each sideline; returns (H, score, per_line)."""
    near_l = _intersect(boundary.left, boundary.near)
    near_r = _intersect(boundary.right, boundary.near)
    if near_l is None or near_r is None:
        return None
    y_near = min(near_l[1], near_r[1])
    span = y_near - boundary.top_y
    # Dilate so 1-px projection error still counts as a hit.
    dil = cv2.dilate(lines_mask, np.ones((3, 3), np.uint8))
    dst = np.float32([[0, 0], [9, 0], [9, 18], [0, 18]])

    def evaluate(yl_vals, yr_vals):
        Hs, Hinv, keys = [], [], []
        for yl in yl_vals:
            for yr in yr_vals:
                fl, fr = _point_on(boundary.left, yl), _point_on(boundary.right, yr)
                src = np.float32([fl, fr, near_r, near_l])
                M = cv2.getPerspectiveTransform(src, dst)
                Hs.append(M)
                Hinv.append(np.linalg.inv(M))
                keys.append((yl, yr))
        per = _score(dil, _sample_points(np.array(Hinv)))
        total = (per * LINE_WEIGHTS).sum(1) / LINE_WEIGHTS.sum()
        k = int(np.argmax(total))
        return keys[k], Hs[k], float(total[k]), per[k]

    # Coarse: the far end line sits in the upper ~85% of the mask's height.
    lo, hi = boundary.top_y - 0.05 * span, y_near - 0.15 * span
    coarse = np.arange(lo, hi, max(span / 120, 1.0))
    (yl, yr), H, s, per = evaluate(coarse, coarse)
    # Fine: ±3 coarse steps at sub-pixel resolution.
    step = coarse[1] - coarse[0]
    (yl, yr), H, s, per = evaluate(np.arange(yl - 3 * step, yl + 3 * step, 0.5),
                                   np.arange(yr - 3 * step, yr + 3 * step, 0.5))
    return H, s, per


def refine_with_lines(h0: Homography, lines_mask: np.ndarray, band_px: float = 4.0):
    """Re-fit each visible model line to nearby line pixels, intersect → keypoints."""
    ys, xs = np.nonzero(lines_mask)
    pix = np.stack([xs, ys], 1).astype(float)
    proj = project_court_lines(h0, samples=60)
    fitted = {}
    for name, poly in proj.items():
        l0 = _line_through(poly[0], poly[-1])
        # only pixels inside the segment's extent and within the band
        d = np.abs(pix @ l0[:2] + l0[2])
        lo, hi = poly.min(0) - band_px, poly.max(0) + band_px
        sel = (d < band_px) & np.all((pix >= lo) & (pix <= hi), axis=1)
        if sel.sum() < 25:
            continue
        fitted[name] = _fit_line_tls(pix[sel])
    # keypoint name → (line A, line B)
    pairs = {
        "far_left": ("far_end", "left_side"), "far_right": ("far_end", "right_side"),
        "far_attack_left": ("far_attack", "left_side"), "far_attack_right": ("far_attack", "right_side"),
        "center_left": ("center", "left_side"), "center_right": ("center", "right_side"),
        "near_attack_left": ("near_attack", "left_side"), "near_attack_right": ("near_attack", "right_side"),
        "near_left": ("near_end", "left_side"), "near_right": ("near_end", "right_side"),
    }
    pts = {}
    for kp, (a, b) in pairs.items():
        if a in fitted and b in fitted:
            p = _intersect(fitted[a], fitted[b])
            if p is not None:
                # reject points that moved implausibly far from the initial guess
                p0 = h0.court_to_image([KEYPOINTS[kp]])[0]
                if np.linalg.norm(p - p0) < 15:
                    pts[kp] = (float(p[0]), float(p[1]))
    return pts


# ----------------------------------------------------------------------------
# Public entry point


@dataclass
class CourtDetection:
    homography: Homography | None
    line_scores: dict[str, float]
    debug: dict


def detect_court(background: np.ndarray, boundary_mask_tol: float = 18.0) -> CourtDetection:
    """Detect the court in a (player-free) background image of one camera view."""
    mask, seed = court_surface_mask(background, tol=boundary_mask_tol)
    lines = line_evidence_mask(background, region=mask)
    # NOTE: the surface mask stops at the *inner* edge of the boundary lines,
    # while by FIVB rules the line belongs to the court. This biases corners
    # inward by one line width (~5 cm, 2-4 px at 720p). Growing the mask over
    # line pixels was tried and leaks into the free zone; fix in refinement.
    boundary = fit_boundary(mask)
    if boundary is None:
        return CourtDetection(None, {}, {"reason": "court boundary not found"})
    res = search_far_corners(boundary, lines)
    if res is None:
        return CourtDetection(None, {}, {"reason": "sidelines do not meet near end line"})
    H, score, per = res
    h0 = Homography(H=H / H[2, 2], source="auto")
    # Seed the refinement with the boundary corners; add line intersections.
    pts = refine_with_lines(h0, lines)
    near_l = _intersect(boundary.left, boundary.near)
    near_r = _intersect(boundary.right, boundary.near)
    pts.setdefault("near_left", tuple(near_l))
    pts.setdefault("near_right", tuple(near_r))
    try:
        h = homography_from_points(pts, source="auto")
    except ValueError:
        h = h0
    # Final confidence: line-overlap score of the refined model × boundary support.
    dil = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    per_ref = _score(dil, _sample_points(h.H_inv[None]))[0]
    line_score = float((per_ref * LINE_WEIGHTS).sum() / LINE_WEIGHTS.sum())
    if line_score < score:          # refinement made it worse → keep the search result
        h, per_ref, line_score = h0, per, score
        h.image_points = {k: tuple(map(float, v)) for k, v in zip(
            ["far_left", "far_right", "near_right", "near_left"],
            h0.court_to_image([[0, 0], [9, 0], [9, 18], [0, 18]]))}
    h.confidence = float(np.clip(line_score * (0.5 + 0.5 * boundary.support), 0, 1))
    return CourtDetection(
        homography=h,
        line_scores={n: round(float(s), 3) for n, s in zip(SCORED_LINES, per_ref)},
        debug={"seed_lab": seed.tolist(), "boundary_support": round(boundary.support, 3),
               "n_keypoints": len(h.image_points)},
    )


def court_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a, b = mask_a > 0, mask_b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def court_polygon_mask(h: Homography, shape) -> np.ndarray:
    """Filled mask of the projected 9x18 court."""
    poly = h.court_to_image([[0, 0], [9, 0], [9, 18], [0, 18]]).astype(np.int32)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, poly, 255)
    return m

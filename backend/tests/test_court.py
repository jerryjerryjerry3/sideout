import cv2
import numpy as np
import pytest

from sideout.court import (KEYPOINTS, Homography, foot_point, homography_from_points,
                           is_in_court, court_side)
from sideout.court_detect import detect_court
from sideout.stage_court import signature, similarity

# A plausible end-line camera: court→image homography for a 1280x720 frame.
TRUE_CORNERS_IMG = np.float32([[300, 350], [980, 350], [1240, 690], [40, 690]])
COURT_CORNERS = np.float32([[0, 0], [9, 0], [9, 18], [0, 18]])
H_TRUE = cv2.getPerspectiveTransform(TRUE_CORNERS_IMG, COURT_CORNERS)


def true_points(names):
    h = Homography(H=H_TRUE)
    return {n: tuple(h.court_to_image([KEYPOINTS[n]])[0]) for n in names}


def test_four_corners_exact():
    h = homography_from_points(true_points(["far_left", "far_right", "near_right", "near_left"]))
    assert h.reprojection_error_px < 1e-6
    assert np.allclose(h.image_to_court([[300, 350]]), [[0, 0]], atol=1e-6)
    assert h.confidence <= 0.9  # 4 points can't be verified


def test_roundtrip():
    h = Homography(H=H_TRUE)
    pts = np.array([[4.5, 9.0], [1.0, 2.0], [8.0, 17.0]])
    assert np.allclose(h.image_to_court(h.court_to_image(pts)), pts, atol=1e-9)


def test_least_squares_with_noise():
    rng = np.random.default_rng(0)
    pts = {k: (x + rng.normal(0, 1.0), y + rng.normal(0, 1.0))
           for k, (x, y) in true_points(list(KEYPOINTS)).items()}
    h = homography_from_points(pts)
    # centre of court within 5 cm despite 1 px click noise
    centre = h.image_to_court(Homography(H=H_TRUE).court_to_image([[4.5, 9]]))[0]
    assert np.linalg.norm(centre - [4.5, 9]) < 0.05
    assert 0 < h.reprojection_error_px < 3


def test_mixed_keypoints_work():
    # near corners out of frame: use far corners + attack-line ends
    h = homography_from_points(true_points(
        ["far_left", "far_right", "near_attack_left", "near_attack_right"]))
    assert np.allclose(h.image_to_court(TRUE_CORNERS_IMG[2:3]), [[9, 18]], atol=1e-4)


def test_too_few_or_collinear_points():
    with pytest.raises(ValueError):
        homography_from_points(true_points(["far_left", "far_right", "near_left"]))
    with pytest.raises(ValueError):  # all on the left sideline
        homography_from_points(true_points(
            ["far_left", "far_attack_left", "center_left", "near_left"]))


def test_serialisation():
    h = homography_from_points(true_points(["far_left", "far_right", "near_right", "near_left"]))
    h2 = Homography.from_dict(h.to_dict())
    assert np.allclose(h.H, h2.H)


def test_court_helpers():
    assert is_in_court(0, 0) and is_in_court(9, 18) and not is_in_court(9.1, 5)
    assert is_in_court(9.1, 5, margin=0.2)
    assert court_side(3) == "far" and court_side(15) == "near"
    assert foot_point((10, 20, 30, 100)) == (20.0, 100.0)


# ---------------------------------------------------------------- detection

def render_synthetic_court(H_court_to_img=None, size=(1280, 720)):
    """Draw a court like the VNL sample: blue free zone, beige court, darker
    front zones, white lines; plus a dark 'crowd' band and a few 'players'."""
    Hc = np.linalg.inv(H_TRUE) if H_court_to_img is None else H_court_to_img
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (40, 30, 60)                              # crowd
    ppm = 40                                           # canvas px per metre
    m = 6                                              # free-zone margin (m)
    canvas = np.zeros(((18 + 2 * m) * ppm, (9 + 2 * m) * ppm, 3), np.uint8)
    canvas[:] = (170, 110, 40)                         # blue free zone (BGR)
    def P(x, y): return int((x + m) * ppm), int((y + m) * ppm)
    cv2.rectangle(canvas, P(0, 0), P(9, 18), (205, 225, 235), -1)    # beige
    cv2.rectangle(canvas, P(0, 6), P(9, 12), (150, 185, 205), -1)    # front zone
    for (a, b) in [((0, 0), (9, 0)), ((0, 18), (9, 18)), ((0, 0), (0, 18)), ((9, 0), (9, 18)),
                   ((0, 6), (9, 6)), ((0, 9), (9, 9)), ((0, 12), (9, 12))]:
        cv2.line(canvas, P(*a), P(*b), (250, 250, 250), 3)
    S = np.array([[ppm, 0, m * ppm], [0, ppm, m * ppm], [0, 0, 1]], float)
    warp = Hc @ np.linalg.inv(S)
    floor = cv2.warpPerspective(canvas, warp, size)
    valid = cv2.warpPerspective(np.full(canvas.shape[:2], 255, np.uint8), warp, size) > 0
    valid[:300] = False                                # stands above the floor
    img[valid] = floor[valid]
    return img


def test_detect_synthetic_court():
    img = render_synthetic_court()
    det = detect_court(img)
    assert det.homography is not None
    got = det.homography.court_to_image(COURT_CORNERS)
    err = np.linalg.norm(got - TRUE_CORNERS_IMG, axis=1)
    assert err.max() < 5.0, err  # ~1 line width; see note in detect_court
    assert det.homography.confidence > 0.5


def test_view_signature_separates_framings():
    a = render_synthetic_court()
    b = a.copy()
    cv2.circle(b, (640, 500), 25, (0, 0, 255), -1)     # a 'player' moved in
    closeup = cv2.resize(a[300:500, 400:700], (1280, 720))
    assert similarity(signature(a), signature(b)) > 0.9
    assert similarity(signature(a), signature(closeup)) < 0.6

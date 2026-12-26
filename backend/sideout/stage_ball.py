"""Stage 3: ball tracking, end to end.

  candidates (YOLO, ball_candidates.py)  +  motion/colour blobs (ball_motion.py)
      → self-supervised patch CNN, retrained per match (ball_classifier.py)
      → streaming rescoring of every candidate (+ lime-colour veto for neon shoes)
      → per-shot tracking, gap filling, Kalman smoothing, 3D arcs (ball_track.py)
      → ball.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import ball_classifier as bc
from .ball_motion import motion_candidates
from .ball_track import track_shot
from .camera import camera_from_homography
from .court import Homography

LIME_LO, LIME_HI = (35, 90, 90), (80, 255, 255)


def lime_fraction(patch: np.ndarray) -> float:
    c = patch[12:20, 12:20]
    m = cv2.inRange(cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_BGR2HSV), LIME_LO, LIME_HI)
    return float((m > 0).mean())


def rescore_stream(video_path: str, rows: np.ndarray, weights: Path, batch_frames: int = 600,
                   log=print) -> np.ndarray:
    """Classifier probability for every candidate without holding all patches."""
    order = np.argsort(rows[:, 0], kind="stable")
    rows_s = rows[order]
    probs = np.zeros(len(rows), np.float32)
    cap = cv2.VideoCapture(video_path)
    if len(rows_s) == 0:
        return probs
    cur = int(rows_s[0, 0]) - 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, cur + 1)
    frame = None
    i, t0 = 0, time.time()
    while i < len(rows_s):
        # one batch = all candidates from the next `batch_frames` frames
        f_end = int(rows_s[i, 0]) + batch_frames
        j = i
        while j < len(rows_s) and rows_s[j, 0] < f_end:
            j += 1
        patches = np.zeros((j - i, bc.PATCH, bc.PATCH, 3), np.uint8)
        for k in range(i, j):
            f = int(rows_s[k, 0])
            while cur < f:
                ok, frame = cap.read()
                cur += 1
                if not ok:
                    break
            patches[k - i] = bc._crop(frame, rows_s[k, 1], rows_s[k, 2])
        p = bc.score(patches, weights)
        lime = np.array([lime_fraction(x) for x in patches])
        p = p * np.clip(1 - 2 * lime, 0, 1)
        probs[order[i:j]] = p
        i = j
    log(f"  rescored {len(rows)} candidates in {time.time() - t0:.0f}s")
    return probs


def track_all(match, out_dir: Path, homography: Homography, allc: np.ndarray, people_np: dict, recover=True) -> dict:
    """Scored sightings → ball.json content. Separate from scoring so it can be re-run in seconds."""
    fps, n = match.match.fps, match.match.frame_count
    cam = camera_from_homography(homography.H, match.match.width, match.match.height)
    shots = match.shots or []
    if not shots:
        shots = [type("S", (), {"start": 0, "end": n})()]
    frames: dict[int, dict] = {}
    segments = []
    for s in shots:
        res = track_shot(allc, s.start, s.end, fps, cam, people_np, recover)
        frames.update(res["frames"])
        segments.extend(res["segments"])

    # compact per-frame table: f → [x, y, conf, visible, cx, cy, h]
    table = {}
    for f, d in sorted(frames.items()):
        cxy = d.get("court_xy")
        table[str(f)] = [d["image_xy"][0], d["image_xy"][1], d["confidence"], int(d["visible"]),
                         cxy[0] if cxy else None, cxy[1] if cxy else None, d.get("height_m")]
    out = {"fps": fps, "columns": ["x", "y", "conf", "visible", "court_x", "court_y", "height_m"],
           "frames": table, "segments": segments,
           "camera": {"f": round(cam.f, 1), "center_m": cam.center.round(2).tolist()}}
    return out


def run(match, out_dir: Path, homography: Homography, log=print, retrain: bool = True) -> dict:
    t0 = time.time()
    video = match.match.video_path
    fps, n = match.match.fps, match.match.frame_count
    yolo_p = out_dir / "ball_candidates.npz"
    if not yolo_p.exists():
        raise SystemExit("run the ball candidate pass first (sideout ball-candidates)")
    yolo = np.load(yolo_p)["rows"]
    mot_p = out_dir / "ball_motion.npz"
    if not mot_p.exists():
        motion_candidates(video, out_dir, log=log)
    mot = np.load(mot_p)["rows"]
    log(f"  candidates: {len(yolo)} detector + {len(mot)} motion")

    people_np = people_boxes(out_dir)          # shoe suppression + classifier negatives

    weights = out_dir / "ball_patch_cnn.pt"
    clf_metrics = {}
    if retrain or not weights.exists():
        X, y = bc.build_training_set(yolo, mot, people_np)
        if y.sum() > 6000:                        # cap positives for speed
            rng = np.random.default_rng(0)
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            keep = np.concatenate([rng.choice(pos, 6000, replace=False),
                                   rng.choice(neg, min(len(neg), 24000), replace=False)])
            X, y = X[keep], y[keep]
        P = bc.extract_patches(video, X)
        clf_metrics = bc.train(P, y, weights, log=log)

    allc = np.vstack([yolo, mot])
    prob = rescore_stream(video, allc, weights, log=log)
    allc = allc.copy()
    # strong detector hits keep their confidence even if the CNN is unsure
    allc[:, 5] = np.where(allc[:, 5] >= bc.POS_CONF, np.maximum(prob, allc[:, 5]), prob)

    np.savez_compressed(out_dir / "ball_rescored.npz", rows=allc.astype(np.float32))
    out = track_all(match, out_dir, homography, allc, people_np)
    frames, segments = out["frames"], out["segments"]
    (out_dir / "ball.json").write_text(json.dumps(out, separators=(",", ":")))
    vis = sum(1 for d in frames.values() if d[3])
    summary = {
        "frames_with_ball": len(frames), "frames_observed": vis,
        "coverage_all_frames": round(len(frames) / n, 3),
        "segments": len(segments), "segments_3d": sum("p0" in s for s in segments),
        "classifier": clf_metrics, "runtime_s": round(time.time() - t0, 1),
    }
    log(f"  ball: {summary}")
    return summary


def people_boxes(out_dir: Path) -> dict[int, np.ndarray]:
    raw = np.load(out_dir / "players_raw.npz")["rows"]
    people: dict[int, list] = {}
    for r in raw:
        people.setdefault(int(r[0]), []).append(r[3:7])
    return {k: np.array(v) for k, v in people.items()}


def retrack(match, out_dir: Path, homography: Homography, log=print) -> dict:
    """Track again from the saved scores (after a tracker change), without the video."""
    t0 = time.time()
    p = out_dir / "ball_rescored.npz"
    if not p.exists():
        raise SystemExit("no saved scores for this match: run `sideout ball` instead")
    out = track_all(match, out_dir, homography, np.load(p)["rows"].astype(float), people_boxes(out_dir))
    (out_dir / "ball.json").write_text(json.dumps(out, separators=(",", ":")))
    st = {**(match.processing.get("ball") or {}), "frames_with_ball": len(out["frames"]),
          "frames_observed": sum(1 for d in out["frames"].values() if d[3]),
          "coverage_all_frames": round(len(out["frames"]) / match.match.frame_count, 3), "segments": len(out["segments"])}
    log(f"  ball re-tracked in {time.time() - t0:.0f}s: {st['frames_with_ball']} frames")
    return st

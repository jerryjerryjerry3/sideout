"""Stage 1: find the camera view(s) of a match and calibrate each to the court.

Broadcast-style end-line footage mixes the static main camera with replays,
close-ups and graphics. We:

1. sample a frame every `every_s` seconds and compute a cheap, low-res court
   surface mask for each;
2. greedily cluster samples whose masks overlap (IoU) → each big cluster is one
   static framing of the main camera ("view"); everything else is "other";
3. per view, take the per-pixel median of its member frames (players vanish)
   and run `detect_court` on it;
4. turn the per-sample labels into frame-range segments (`view_segments`).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .court_detect import detect_court, median_background
from .render import draw_court_overlay, warp_topdown
from .schema import CameraView, HomographyModel, ViewSegment
from .video import Video

SIG_SIZE = (96, 54)     # thumbnail used as a framing signature
SIM_SAME_VIEW = 0.80    # normalised correlation: same static framing
SIM_MERGE = 0.90        # merge clusters whose mean signatures agree this well
MIN_VIEW_SHARE = 0.05   # a view needs ≥5% of samples
REVIEW_CONFIDENCE = 0.45


def signature(frame: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance blurred grey thumbnail.

    For a static camera, players are small next to the court/stands/net, so two
    frames of the same framing correlate > 0.85 while replays, close-ups and
    graphics correlate far lower.
    """
    g = cv2.cvtColor(cv2.resize(frame, SIG_SIZE, interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    return (g - g.mean()) / (g.std() + 1e-6)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).mean())


def run(video: Video, out_dir: Path, every_s: float = 2.0, log=print) -> dict:
    t0 = time.time()
    fps, n = video.info.fps, video.info.frame_count
    samples: list[tuple[int, np.ndarray]] = []
    for idx, frame in video.sample(every_s):
        samples.append((idx, signature(frame)))
    log(f"  sampled {len(samples)} frames in {time.time() - t0:.1f}s")

    # --- greedy clustering of framing signatures --------------------------
    protos: list[np.ndarray] = []
    members: list[list[int]] = []
    for i, (_, sg) in enumerate(samples):
        sims = [similarity(sg, p) for p in protos]
        k = int(np.argmax(sims)) if sims else -1
        if k >= 0 and sims[k] >= SIM_SAME_VIEW:
            members[k].append(i)
        else:
            protos.append(sg)
            members.append([i])
    # merge clusters whose mean signatures agree (greedy order can split a view)
    means = [np.mean([samples[i][1] for i in m], 0) for m in members]
    order = sorted(range(len(members)), key=lambda k: -len(members[k]))
    groups: list[list[int]] = []
    gmeans: list[np.ndarray] = []
    for k in order:
        sims = [similarity(means[k], gm) for gm in gmeans]
        j = int(np.argmax(sims)) if sims else -1
        if j >= 0 and sims[j] >= SIM_MERGE:
            groups[j].extend(members[k])
        else:
            groups.append(list(members[k]))
            gmeans.append(means[k])
    keep = [g for g in groups if len(g) >= max(3, MIN_VIEW_SHARE * len(samples))]
    labels: list[int | None] = [None] * len(samples)
    for j, g in enumerate(keep):
        for i in g:
            labels[i] = j
    members = [sorted(g) for g in keep]
    keep = list(range(len(members)))
    remap = {k: k for k in keep}

    # --- per-view background + court detection --------------------------------
    views: list[CameraView] = []
    stability: dict[int, dict | None] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in keep:
        j = remap[k]
        idxs = [samples[i][0] for i in members[k]]
        pick = np.linspace(0, len(idxs) - 1, min(40, len(idxs))).astype(int)
        frames = [video.frame(idxs[p]) for p in pick]
        bg = median_background(frames)
        bg_path = out_dir / f"view{j}_background.jpg"
        cv2.imwrite(str(bg_path), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
        det = detect_court(bg)
        h = det.homography
        view = CameraView(
            id=j, sample_frame=idxs[len(idxs) // 2], background_path=bg_path.name,
            n_samples=len(idxs), line_scores=det.line_scores,
            homography=HomographyModel(**h.to_dict()) if h else None,
            needs_review=(h is None or h.confidence < REVIEW_CONFIDENCE),
        )
        views.append(view)
        if h is not None:
            cv2.imwrite(str(out_dir / f"view{j}_overlay.jpg"),
                        draw_court_overlay(bg, h, f"view {j}  conf {h.confidence:.2f}"))
            cv2.imwrite(str(out_dir / f"view{j}_topdown.jpg"), warp_topdown(bg, h))
        stab = _stability(video, idxs, h) if h is not None else None
        stability[j] = stab
        log(f"  view {j}: {len(idxs)} samples, confidence "
            f"{h.confidence if h else 0:.2f}, lines {det.line_scores}, "
            f"stability {stab}")

    segments = _segments([s[0] for s in samples], labels, every_s, fps, n)
    main_s = sum((s.end - s.start) for s in segments if s.view_id is not None) / fps
    stats = {"runtime_s": round(time.time() - t0, 1), "samples": len(samples),
             "every_s": every_s, "main_camera_share": round(main_s / (n / fps), 3),
             "views": len(views), "stability": stability}
    return {"views": views, "view_segments": segments, "stats": stats}


def _stability(video: Video, idxs: list[int], h, chunks: int = 4) -> dict | None:
    """Re-detect the court on `chunks` time slices of a view and compare corners
    with the view's homography. Measures camera drift + detector repeatability
    without ground truth. Slices whose own detection is low-confidence count
    as failures (they would be flagged for review) and are excluded from drift.
    """
    if len(idxs) < chunks * 10:
        return None
    corners = [[0, 0], [9, 0], [9, 18], [0, 18]]
    ref = h.court_to_image(corners)
    drift, failed = [], 0
    for part in np.array_split(np.array(idxs), chunks):
        pick = np.linspace(0, len(part) - 1, min(30, len(part))).astype(int)
        det = detect_court(median_background([video.frame(int(part[p])) for p in pick]))
        if det.homography is None or det.homography.confidence < REVIEW_CONFIDENCE:
            failed += 1
            continue
        got = det.homography.court_to_image(corners)
        drift.append(float(np.linalg.norm(got - ref, axis=1).max()))
    return {"max_corner_drift_px": round(max(drift), 2) if drift else None,
            "slices": chunks, "slices_failed": failed}


def _segments(frame_idxs, labels, every_s, fps, n) -> list[ViewSegment]:
    """Run-length encode per-sample labels into frame ranges (boundaries at midpoints)."""
    segs: list[ViewSegment] = []
    half = int(round(every_s * fps / 2))
    for i, (f, lab) in enumerate(zip(frame_idxs, labels)):
        start = 0 if i == 0 else f - half
        end = n if i == len(frame_idxs) - 1 else f + half
        if segs and segs[-1].view_id == lab:
            segs[-1].end = end
        else:
            segs.append(ViewSegment(start=max(start, 0), end=min(end, n), view_id=lab))
    return segs

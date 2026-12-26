"""Stage 3a: per-frame ball *candidates* (high recall, low precision).

YOLO11 (COCO class 32 'sports ball') at full resolution with a very low
confidence threshold. Most candidates are false positives (shoes, knee pads,
painted dashes); `ball_track.py` picks the physically consistent chain.

A fine-tuned volleyball detector (see notebooks/finetune_ball.ipynb) can be
dropped in with --model; nothing else changes.

Output: ball_candidates.npz with rows (frame, cx, cy, w, h, conf).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np


def detect_candidates(video_path: str, out_dir: Path, model_name: str = "yolo11s.pt",
                      imgsz: int = 1280, conf: float = 0.02, ball_class: int = 32,
                      start: int = 0, end: int | None = None, device: str | None = None,
                      checkpoint_every: int = 4500, log=print) -> Path:
    import torch
    from ultralytics import YOLO

    device = device or ("mps" if torch.backends.mps.is_available()
                        else "cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    final, ckpt = out_dir / "ball_candidates.npz", out_dir / "ball_candidates.partial.npz"
    rows: list[np.ndarray] = []
    begin = start
    if ckpt.exists():
        z = np.load(ckpt)
        rows, begin = [z["rows"]], int(z["next_frame"])
        log(f"  resuming from frame {begin}")
    weights = Path(__file__).resolve().parents[2] / "models" / model_name
    model = YOLO(str(weights) if weights.exists() else model_name)
    # custom single-class models put the ball at class 0
    cls = [ball_class] if len(model.names) > 1 else None
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n if end is None else min(end, n)
    cap.set(cv2.CAP_PROP_POS_FRAMES, begin)
    t0, buf = time.time(), []
    for fi in range(begin, end):
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=imgsz, conf=conf, classes=cls, device=device, verbose=False)[0]
        if len(r.boxes):
            b = r.boxes.xyxy.cpu().numpy()
            c = r.boxes.conf.cpu().numpy()
            for bb, cc in zip(b, c):
                buf.append([fi, (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, bb[2] - bb[0], bb[3] - bb[1], cc])
        if (fi - begin + 1) % checkpoint_every == 0:
            rows.append(np.array(buf, np.float32).reshape(-1, 6))
            buf = []
            np.savez(ckpt, rows=np.concatenate(rows), next_frame=fi + 1)
            fps = (fi - begin + 1) / (time.time() - t0)
            log(f"  frame {fi + 1}/{end}  {fps:.1f} fps  eta {(end - fi) / fps / 60:.1f} min")
    rows.append(np.array(buf, np.float32).reshape(-1, 6))
    allr = np.concatenate(rows)
    np.savez_compressed(final, rows=allr, start=start, end=end)
    if ckpt.exists():
        ckpt.unlink()
    log(f"  ball candidates: {len(allr)} in {time.time() - t0:.0f}s")
    return final

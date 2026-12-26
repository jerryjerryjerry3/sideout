"""Stage 3a'': self-supervised ball/not-ball patch classifier.

No hand labels needed:
* positives = COCO-detector hits with conf ≥ POS_CONF (visually ~90% real
  balls on the sample: in flight, blurred, held by servers, on the floor);
* negatives = low-confidence and motion candidates on players' legs, feet
  and hands (where nearly all false positives come from), plus random
  low-confidence candidates elsewhere, excluding anything near a positive.

A tiny CNN on 32×32 crops then rescores *every* candidate, so motion-blob
candidates can also become anchors when they look like a ball.
When hand labels exist (Phase 9 labeling tool), they replace pseudo-labels.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

PATCH = 32
POS_CONF = 0.4


def _crop(frame: np.ndarray, x: float, y: float, size: int = PATCH) -> np.ndarray:
    h = size // 2
    pad = cv2.copyMakeBorder(frame, h, h, h, h, cv2.BORDER_REFLECT)
    xi, yi = int(round(x)), int(round(y))
    return pad[yi:yi + size, xi:xi + size]


def extract_patches(video_path: str, rows: np.ndarray) -> np.ndarray:
    """Crop a patch for every candidate row (frame, cx, cy, …), sequential decode."""
    order = np.argsort(rows[:, 0], kind="stable")
    out = np.zeros((len(rows), PATCH, PATCH, 3), np.uint8)
    cap = cv2.VideoCapture(video_path)
    f0 = int(rows[order[0], 0]) if len(rows) else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cur, frame = f0 - 1, None
    for i in order:
        f = int(rows[i, 0])
        while cur < f:
            ok, frame = cap.read()
            cur += 1
            if not ok:
                return out
        out[i] = _crop(frame, rows[i, 1], rows[i, 2])
    return out


def build_training_set(yolo: np.ndarray, motion: np.ndarray, people: dict[int, np.ndarray],
                       max_neg_ratio: float = 4.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    pos = yolo[yolo[:, 5] >= POS_CONF]
    pos_by_frame: dict[int, np.ndarray] = {}
    for r in pos:
        pos_by_frame.setdefault(int(r[0]), []).append(r[1:3])
    pos_by_frame = {k: np.array(v) for k, v in pos_by_frame.items()}
    # near-positive frames: also skip negatives in ±1 frames
    def near_pos(r):
        for df in (-1, 0, 1):
            p = pos_by_frame.get(int(r[0]) + df)
            if p is not None and (np.linalg.norm(p - r[1:3], axis=1) < 40).any():
                return True
        return False
    pool = np.vstack([yolo[yolo[:, 5] < 0.1], motion])
    on_body, elsewhere = [], []
    for r in pool[rng.permutation(len(pool))[:200000]]:
        if near_pos(r):
            continue
        b = people.get(int(r[0]))
        inside = False
        if b is not None and len(b):
            inside = ((r[1] > b[:, 0]) & (r[1] < b[:, 2]) & (r[2] > b[:, 1]) & (r[2] < b[:, 3])).any()
        (on_body if inside else elsewhere).append(r)
    n_neg = int(max_neg_ratio * len(pos))
    on_body, elsewhere = np.array(on_body), np.array(elsewhere)
    nb = min(len(on_body), int(0.7 * n_neg))
    ne = min(len(elsewhere), n_neg - nb)
    neg = np.vstack([on_body[rng.permutation(len(on_body))[:nb]],
                     elsewhere[rng.permutation(len(elsewhere))[:ne]]])
    X = np.vstack([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(np.float32)
    return X, y


def _net():
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, 1))


def _augment(x: np.ndarray, rng) -> np.ndarray:
    """Flips, brightness/contrast jitter and random motion blur (fast balls)."""
    out = x.copy()
    for i in range(len(out)):
        p = out[i]
        if rng.random() < 0.5:
            p = p[:, ::-1]
        if rng.random() < 0.5:
            p = p[::-1]
        if rng.random() < 0.4:
            k = int(rng.integers(3, 9))
            ker = np.zeros((k, k), np.float32)
            ker[k // 2] = 1.0 / k
            M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1)
            ker = cv2.warpAffine(ker, M, (k, k))
            ker /= max(ker.sum(), 1e-6)
            p = cv2.filter2D(np.ascontiguousarray(p), -1, ker)
        a, b = rng.uniform(0.75, 1.25), rng.uniform(-20, 20)
        out[i] = np.clip(p.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return out


def train(patches: np.ndarray, y: np.ndarray, out_path: Path, epochs: int = 12, log=print) -> dict:
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    n_val = len(y) // 5
    va, tr = idx[:n_val], idx[n_val:]
    net = _net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    pos_w = torch.tensor([float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))], dtype=torch.float32, device=dev)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)

    def to_t(x):
        return torch.from_numpy(x.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(dev)

    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            xb = to_t(_augment(patches[b], rng))
            yb = torch.from_numpy(y[b]).to(dev)
            opt.zero_grad()
            loss = lossf(net(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pv = torch.sigmoid(net(to_t(patches[va])).squeeze(1)).cpu().numpy()
    yv = y[va]
    pred = pv >= 0.5
    tp, fp, fn = int((pred & (yv == 1)).sum()), int((pred & (yv == 0)).sum()), int((~pred & (yv == 1)).sum())
    metrics = {"val_precision": round(tp / max(tp + fp, 1), 3), "val_recall": round(tp / max(tp + fn, 1), 3),
               "n_train": int(len(tr)), "n_val": int(len(va)), "n_pos": int(y.sum()),
               "train_s": round(time.time() - t0, 1),
               "note": "validated against pseudo-labels, not hand labels"}
    torch.save(net.state_dict(), out_path)
    log(f"  ball classifier: {metrics}")
    return metrics


def score(patches: np.ndarray, weights: Path, batch: int = 4096) -> np.ndarray:
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = _net().to(dev)
    net.load_state_dict(torch.load(weights, map_location=dev))
    net.eval()
    out = np.zeros(len(patches), np.float32)
    with torch.no_grad():
        for s in range(0, len(patches), batch):
            x = torch.from_numpy(patches[s:s + batch].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(dev)
            out[s:s + batch] = torch.sigmoid(net(x).squeeze(1)).cpu().numpy()
    return out

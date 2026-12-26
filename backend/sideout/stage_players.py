"""Stage 2: player detection, pose, tracking, team assignment.

Two passes:

* **detect** (slow, GPU): decode every frame once; detect people with
  YOLO11-pose, track them with ByteTrack, detect hard cuts (this kind of
  upload is edited, with cuts between rallies) and reset the tracker at each
  cut so IDs never jump across a cut. Writes `players_raw.npz` (checkpointed,
  resumable).
* **postprocess** (fast, CPU, re-runnable): foot point → court metres, light
  smoothing, player-vs-official classification, team assignment, then writes
  UI chunks (`tracks/chunk_XXXXX.json`) and track summaries.

Team assignment uses *court side* as the primary cue: during a shot each team
stays on its side of the net. Jersey colour only decides which team is on
which side for each shot (2-means over per-shot, per-side colour), so a
libero in a different shirt still gets the right team.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .court import COURT_L, COURT_W, NET_Y, Homography

# Raw row layout (float32):
# 0 frame, 1 shot, 2 local_tid, 3-6 bbox x1 y1 x2 y2, 7 conf,
# 8-58 keypoints (17 × x, y, conf), 59-61 torso Lab colour
N_KP = 17
COL_KP = 8
COL_LAB = COL_KP + 3 * N_KP
N_COLS = COL_LAB + 3

# COCO keypoint indices
L_SHO, R_SHO, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 11, 12, 15, 16
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]

# People whose feet project outside this box are spectators/bench: drop early.
KEEP_X = (-3.0, COURT_W + 3.0)
KEEP_Y = (-7.0, COURT_L + 7.0)


# --------------------------------------------------------------------------- cuts

class CutDetector:
    """Hard-cut detector on tiny grey thumbnails.

    A cut makes many pixels change at once. We flag frame t if the fraction of
    changed pixels is > `abs_thresh` *and* ≥ `ratio`× the recent median (so
    fast camera-less motion like a crowd of players doesn't trigger it).
    """

    def __init__(self, abs_thresh=0.08, ratio=3.0, min_gap_frames=15):
        self.prev = None
        self.hist: list[float] = []
        self.abs_thresh, self.ratio, self.min_gap = abs_thresh, ratio, min_gap_frames
        self.last_cut = -10 ** 9

    def __call__(self, frame_idx: int, frame: np.ndarray) -> bool:
        g = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.int16)
        cut = False
        if self.prev is not None:
            v = float((np.abs(g - self.prev) > 25).mean())
            base = float(np.median(self.hist[-30:])) if self.hist else v
            if v > self.abs_thresh and v >= self.ratio * max(base, 0.005) \
                    and frame_idx - self.last_cut >= self.min_gap:
                cut = True
                self.last_cut = frame_idx
            self.hist.append(v)
        self.prev = g
        return cut


# --------------------------------------------------------------------------- colour

def torso_lab(img_lab: np.ndarray, box, kp) -> np.ndarray:
    """Median Lab colour of the shirt.

    Uses the shoulder-hip quadrilateral when those keypoints are confident,
    else the upper-middle of the box. Shrunk inward so the arms and the
    background are mostly excluded.
    """
    h, w = img_lab.shape[:2]
    pts = kp[[L_SHO, R_SHO, R_HIP, L_HIP]]
    if (pts[:, 2] > 0.5).all():
        c = pts[:, :2].mean(0)
        poly = (c + 0.6 * (pts[:, :2] - c)).astype(np.int32)
        x0, y0 = np.clip(poly.min(0), 0, [w - 1, h - 1])
        x1, y1 = np.clip(poly.max(0) + 1, 1, [w, h])
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillConvexPoly(m, poly - [x0, y0], 1)
            px = img_lab[y0:y1, x0:x1][m > 0]
            if len(px) >= 6:
                return np.median(px, axis=0)
    x1b, y1b, x2b, y2b = box
    bw, bh = x2b - x1b, y2b - y1b
    xa, xb = int(x1b + 0.3 * bw), int(x1b + 0.7 * bw)
    ya, yb = int(y1b + 0.2 * bh), int(y1b + 0.45 * bh)
    xa, xb = np.clip([xa, xb], 0, w)
    ya, yb = np.clip([ya, yb], 0, h)
    patch = img_lab[ya:max(yb, ya + 1), xa:max(xb, xa + 1)].reshape(-1, 3)
    return np.median(patch, axis=0) if len(patch) else np.zeros(3)


def foot_points(rows: np.ndarray, frame_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Ground contact per detection: mean of confident ankles (nudged down a
    bit, ankles sit ~8 cm above the floor), else the bbox bottom-centre.
    Returns (points (N,2), reliable (N,) bool): False when the feet are cut
    off by the bottom of the frame and no ankle is visible."""
    kp = rows[:, COL_KP:COL_LAB].reshape(-1, N_KP, 3)
    ank = kp[:, [L_ANK, R_ANK]]
    ok = ank[:, :, 2] > 0.5
    n = ok.sum(1)
    bx = (rows[:, 3] + rows[:, 5]) / 2
    by = rows[:, 6]
    ax = np.where(n > 0, (ank[:, :, 0] * ok).sum(1) / np.maximum(n, 1), bx)
    ay = np.where(n > 0, (ank[:, :, 1] * ok).sum(1) / np.maximum(n, 1), by)
    bh = rows[:, 6] - rows[:, 4]
    ay = np.where(n > 0, np.minimum(ay + 0.03 * bh, by), ay)
    reliable = (n > 0) | (rows[:, 6] < frame_h - 3)
    return np.stack([ax, ay], 1), reliable


# --------------------------------------------------------------------------- detect pass

def detect(video_path: str, h: Homography, out_dir: Path, model_name="yolo11s-pose.pt",
           imgsz=1280, conf=0.25, device=None, start=0, end=None, log=print,
           checkpoint_every=4500) -> Path:
    """Detection + pose + tracking pass. Resumable via checkpoint files."""
    import torch
    from ultralytics import YOLO

    device = device or ("mps" if torch.backends.mps.is_available()
                        else "cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "players_raw.partial.npz"
    final = out_dir / "players_raw.npz"
    rows: list[np.ndarray] = []
    cuts: list[int] = []
    begin = start
    if ckpt.exists():
        z = np.load(ckpt)
        rows = [z["rows"]]
        cuts = z["cuts"].tolist()
        begin = int(z["next_frame"])
        log(f"  resuming from frame {begin}")
    weights = Path(__file__).resolve().parents[2] / "models" / model_name
    model = YOLO(str(weights) if weights.exists() else model_name)
    cap = cv2.VideoCapture(video_path)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n_total if end is None else min(end, n_total)
    cap.set(cv2.CAP_PROP_POS_FRAMES, begin)
    H = h.H
    cut_det = CutDetector()
    shot = len(cuts)
    fresh = True
    t0 = time.time()
    buf: list[list[float]] = []
    for fi in range(begin, end):
        ok, frame = cap.read()
        if not ok:
            break
        if cut_det(fi, frame) and fi != begin:
            cuts.append(fi)
            shot += 1
            fresh = True
        r = model.track(frame, persist=not fresh, tracker="bytetrack.yaml", imgsz=imgsz,
                        conf=conf, classes=[0], device=device, verbose=False)[0]
        fresh = False
        if r.boxes is None or r.boxes.id is None or len(r.boxes) == 0:
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy()
        kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((len(boxes), N_KP, 3))
        feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1)
        court = cv2.perspectiveTransform(feet.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
        keep = ((court[:, 0] > KEEP_X[0]) & (court[:, 0] < KEEP_X[1]) &
                (court[:, 1] > KEEP_Y[0]) & (court[:, 1] < KEEP_Y[1]))
        if not keep.any():
            continue
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        for j in np.flatnonzero(keep):
            row = np.zeros(N_COLS, np.float32)
            row[0], row[1], row[2] = fi, shot, ids[j]
            row[3:7] = boxes[j]
            row[7] = cf[j]
            row[COL_KP:COL_LAB] = kps[j].reshape(-1)
            row[COL_LAB:] = torso_lab(lab, boxes[j], kps[j])
            buf.append(row)
        if (fi - begin + 1) % checkpoint_every == 0:
            rows.append(np.array(buf, np.float32).reshape(-1, N_COLS))
            buf = []
            np.savez(ckpt, rows=np.concatenate(rows), cuts=np.array(cuts), next_frame=fi + 1)
            el = time.time() - t0
            fps = (fi - begin + 1) / el
            log(f"  frame {fi + 1}/{end}  {fps:.1f} fps  eta {(end - fi) / fps / 60:.1f} min")
    rows.append(np.array(buf, np.float32).reshape(-1, N_COLS))
    allrows = np.concatenate(rows)
    np.savez_compressed(final, rows=allrows, cuts=np.array(cuts), start=start, end=end)
    if ckpt.exists():
        ckpt.unlink()
    log(f"  detect pass done: {len(allrows)} detections, {len(cuts)} cuts, {time.time() - t0:.0f}s")
    return final


# --------------------------------------------------------------------------- postprocess

def _smooth(values: np.ndarray, k: int = 5) -> np.ndarray:
    if len(values) < k:
        return values
    pad = k // 2
    p = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(p[:, c], ker, mode="valid") for c in range(values.shape[1])], 1)


def stitch_tracklets(rows: np.ndarray, gid: np.ndarray, court: np.ndarray, fps: float,
                     max_gap_s: float = 1.0, max_speed: float = 6.0, max_color: float = 18.0) -> np.ndarray:
    """Join tracklets that the tracker split (occlusion at the net, crossing).

    Within one shot, tracklet B continues tracklet A if B starts after A ends,
    within `max_gap_s`, and A's last court position → B's first is reachable
    at ≤ `max_speed` m/s (+0.5 m slack), and their shirt colours agree.
    Greedy by smallest gap. Returns relabelled ids (same order as input).
    """
    gid = gid.copy()
    info = {}
    for t in np.unique(gid):
        idx = np.flatnonzero(gid == t)
        f = rows[idx, 0]
        a, b = idx[np.argmin(f)], idx[np.argmax(f)]
        info[int(t)] = dict(shot=int(rows[a, 1]), f0=float(rows[a, 0]), f1=float(rows[b, 0]),
                            p0=court[a], p1=court[b],
                            col=np.median(rows[idx, COL_LAB:], 0), n=len(idx))
    by_shot: dict[int, list[int]] = {}
    for t, d in info.items():
        by_shot.setdefault(d["shot"], []).append(t)
    parent = {t: t for t in info}

    def root(t):
        while parent[t] != t:
            t = parent[t]
        return t

    for shot, ts in by_shot.items():
        cands = []
        for a in ts:
            for b in ts:
                if a == b:
                    continue
                gap = (info[b]["f0"] - info[a]["f1"]) / fps
                if not 0 < gap <= max_gap_s:
                    continue
                dist = float(np.linalg.norm(info[b]["p0"] - info[a]["p1"]))
                if dist > max_speed * gap + 0.5:
                    continue
                if np.linalg.norm(info[b]["col"] - info[a]["col"]) > max_color:
                    continue
                cands.append((gap + dist / 10, a, b))
        used_tail, used_head = set(), set()
        for _, a, b in sorted(cands):
            if a in used_tail or b in used_head:
                continue
            # a's chain end must not already be linked
            parent[b] = root(a)
            used_tail.add(a)
            used_head.add(b)
    mapping = {t: root(t) for t in info}
    return np.array([mapping[int(t)] for t in gid], dtype=gid.dtype)


def classify_roles(track_xy: dict[int, np.ndarray], min_obs: int = 10,
                   in_frac: float = 0.6, margin_x: float = 1.0) -> dict[int, str]:
    """'player' if the track's feet are mostly inside the court band, else 'official'.

    The band is the court ±`margin_x` across (excludes referees and line judges
    who stand beside the court) and generous behind the end lines (servers).
    """
    roles = {}
    for tid, xy in track_xy.items():
        if len(xy) < min_obs:
            roles[tid] = "noise"
            continue
        inside = ((xy[:, 0] >= -margin_x) & (xy[:, 0] <= COURT_W + margin_x) &
                  (xy[:, 1] >= -5.0) & (xy[:, 1] <= COURT_L + 5.0))
        med = np.median(xy, 0)
        spread = float(np.linalg.norm(xy.std(0)))
        # second referee / scorer side: parked beside a net post, barely moving
        by_post = (med[0] < -0.3 or med[0] > COURT_W + 0.3) and abs(med[1] - NET_Y) < 2.0
        if by_post and spread < 0.6:
            roles[tid] = "official"
            continue
        strict = ((xy[:, 0] >= -0.3) & (xy[:, 0] <= COURT_W + 0.3) &
                  (xy[:, 1] >= -0.3) & (xy[:, 1] <= COURT_L + 0.3)).mean()
        # Players spend real time inside the court; servers start behind the
        # end line but move a lot. Line judges / players waiting in the
        # replacement zone stand just outside and barely move.
        is_player = strict >= 0.4 or (inside.mean() >= in_frac and spread >= 1.0)
        roles[tid] = "player" if is_player else "official"
    return roles


def assign_teams(shot_side_colors: dict[tuple[int, str], np.ndarray]) -> tuple[dict[tuple[int, str], str], np.ndarray]:
    """Decide which team is on which side for every shot.

    Input: (shot, 'far'|'near') → median shirt Lab of the players on that side.
    We 2-means cluster all side colours, with the constraint that the two sides
    of one shot get different teams (pick the better of the two assignments
    per shot against the current centres). Returns ((shot, side) → 'A'|'B',
    centres (2,3) in Lab). Team 'A' is the cluster first seen on the far side.
    """
    keys = sorted(shot_side_colors)
    if not keys:
        return {}, np.zeros((2, 3))
    shots = sorted({s for s, _ in keys})
    X = np.array([shot_side_colors[k] for k in keys])
    # init: the two colours of the first shot that has both sides
    first = next((s for s in shots if (s, "far") in shot_side_colors and (s, "near") in shot_side_colors), None)
    if first is None:
        c = np.array([X.mean(0), X.mean(0) + 1])
    else:
        c = np.array([shot_side_colors[(first, "far")], shot_side_colors[(first, "near")]], float)
    assign: dict[tuple[int, str], int] = {}
    for _ in range(20):
        for s in shots:
            far, near = shot_side_colors.get((s, "far")), shot_side_colors.get((s, "near"))
            if far is not None and near is not None:
                keep = np.linalg.norm(far - c[0]) + np.linalg.norm(near - c[1])
                swap = np.linalg.norm(far - c[1]) + np.linalg.norm(near - c[0])
                assign[(s, "far")], assign[(s, "near")] = (0, 1) if keep <= swap else (1, 0)
            else:
                side, col = ("far", far) if far is not None else ("near", near)
                assign[(s, side)] = int(np.argmin(np.linalg.norm(c - col, axis=1)))
        newc = np.array([X[[assign[k] == t for k in keys]].mean(0) if any(assign[k] == t for k in keys) else c[t]
                         for t in (0, 1)])
        if np.allclose(newc, c):
            break
        c = newc
    return {k: "AB"[v] for k, v in assign.items()}, c


def team_for_track(color, centres, side_team, decisive: float = 0.6):
    """Jersey colour wins when it is clearly closer to one team's colour
    (handles players whose feet project across the net while blocking);
    otherwise (liberos in a third colour, bad crops) fall back to the team that
    owns the track's court side in that shot."""
    d = np.linalg.norm(centres - color, axis=1)
    if d.min() < decisive * d.max():
        return "AB"[int(np.argmin(d))]
    return side_team


def lab_to_hex(lab) -> str:
    px = np.uint8([[np.clip(lab, 0, 255)]])
    b, g, r = cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0]
    return f"#{r:02x}{g:02x}{b:02x}"


def postprocess(raw_path: Path, h: Homography, fps: float, frame_count: int, frame_h: int,
                out_dir: Path, chunk_frames: int = 300, log=print) -> dict:
    z = np.load(raw_path)
    rows, cuts = z["rows"], z["cuts"].astype(int).tolist()
    if len(rows) == 0:
        raise RuntimeError("no detections")
    # global track id: unique per (shot, local id)
    gid = (rows[:, 1].astype(np.int64) * 10000 + rows[:, 2].astype(np.int64))
    feet, reliable = foot_points(rows, frame_h)
    court = h.image_to_court(feet)

    # per-track smoothing (tracks are contiguous within a shot)
    order = np.lexsort((rows[:, 0], gid))
    rows, gid, feet, reliable, court = rows[order], gid[order], feet[order], reliable[order], court[order]
    uniq, starts = np.unique(gid, return_index=True)
    bounds = list(starts) + [len(gid)]
    track_xy = {}
    for k, t in enumerate(uniq):
        a, b = bounds[k], bounds[k + 1]
        court[a:b] = _smooth(court[a:b])
        track_xy[int(t)] = court[a:b]
    gid = stitch_tracklets(rows, gid, court, fps)
    # re-sort after relabelling
    order = np.lexsort((rows[:, 0], gid))
    rows, gid, feet, reliable, court = rows[order], gid[order], feet[order], reliable[order], court[order]
    uniq, starts = np.unique(gid, return_index=True)
    bounds = list(starts) + [len(gid)]
    track_xy = {int(t): court[bounds[k]:bounds[k + 1]] for k, t in enumerate(uniq)}
    roles = classify_roles(track_xy)

    # side colours per shot (players only; a track's side = median court y)
    side_cols: dict[tuple[int, str], list] = {}
    track_side, track_shot = {}, {}
    for k, t in enumerate(uniq):
        if roles[int(t)] != "player":
            continue
        a, b = bounds[k], bounds[k + 1]
        side = "far" if np.median(court[a:b, 1]) < NET_Y else "near"
        shot = int(rows[a, 1])
        track_side[int(t)], track_shot[int(t)] = side, shot
        side_cols.setdefault((shot, side), []).append(np.median(rows[a:b, COL_LAB:], 0))
    side_color = {k: np.median(np.array(v), 0) for k, v in side_cols.items()}
    team_of_side, centres = assign_teams(side_color)
    track_color = {int(t): np.median(rows[bounds[k]:bounds[k + 1], COL_LAB:], 0)
                   for k, t in enumerate(uniq)}
    team = {t: team_for_track(track_color[t], centres,
                              team_of_side.get((track_shot[t], track_side[t])))
            for t in track_side}

    # shots table
    edges = [0] + cuts + [frame_count]
    shots = [{"id": i, "start": int(edges[i]), "end": int(edges[i + 1]),
              "far_team": team_of_side.get((i, "far")), "near_team": team_of_side.get((i, "near"))}
             for i in range(len(edges) - 1)]

    # track summaries
    tracks = []
    for k, t in enumerate(uniq):
        a, b = bounds[k], bounds[k + 1]
        tracks.append({"id": int(t), "shot": int(rows[a, 1]), "role": roles[int(t)],
                       "team": team.get(int(t)), "side": track_side.get(int(t)),
                       "first": int(rows[a, 0]), "last": int(rows[b - 1, 0]), "n": int(b - a),
                       "color": lab_to_hex(np.median(rows[a:b, COL_LAB:], 0))})

    # UI chunks: frame-ordered, players only
    tdir = out_dir / "tracks"
    tdir.mkdir(parents=True, exist_ok=True)
    for old in tdir.glob("chunk_*.json"):
        old.unlink()
    keep = np.array([roles[int(t)] == "player" for t in gid])
    fo = np.lexsort((gid[keep], rows[keep, 0]))
    R, G, C, F, REL = rows[keep][fo], gid[keep][fo], court[keep][fo], feet[keep][fo], reliable[keep][fo]
    frames_idx = R[:, 0].astype(int)
    n_chunks = (frame_count + chunk_frames - 1) // chunk_frames
    ptr = 0
    for ci in range(n_chunks):
        lo, hi = ci * chunk_frames, (ci + 1) * chunk_frames
        j0 = ptr
        while ptr < len(frames_idx) and frames_idx[ptr] < hi:
            ptr += 1
        frames: dict[str, list] = {}
        for j in range(j0, ptr):
            kp = R[j, COL_KP:COL_LAB].reshape(N_KP, 3)
            frames.setdefault(str(frames_idx[j]), []).append([
                int(G[j]), team.get(int(G[j])),
                *[round(float(v), 1) for v in R[j, 3:7]], round(float(R[j, 7]), 2),
                round(float(C[j, 0]), 2), round(float(C[j, 1]), 2), bool(REL[j]),
                [int(round(v)) for v in kp[:, :2].reshape(-1)],
                [int(round(100 * v)) for v in kp[:, 2]],
            ])
        (tdir / f"chunk_{ci:05d}.json").write_text(json.dumps({"start": lo, "end": hi, "frames": frames},
                                                              separators=(",", ":")))
    n_players = [len(v) for v in json.loads((tdir / f"chunk_{min(5, n_chunks - 1):05d}.json").read_text())["frames"].values()]
    summary = {
        "detections": int(len(rows)), "player_detections": int(keep.sum()),
        "tracks": len(tracks), "player_tracks": sum(t["role"] == "player" for t in tracks),
        "official_tracks": sum(t["role"] == "official" for t in tracks),
        "shots": len(shots), "chunk_frames": chunk_frames,
        "team_colors": {"A": lab_to_hex(centres[0]), "B": lab_to_hex(centres[1])},
        "feet_unreliable_frac": round(float(1 - reliable[keep].mean()), 3),
        "median_players_per_frame_sample": float(np.median(n_players)) if n_players else 0,
    }
    (out_dir / "tracks.json").write_text(json.dumps({"tracks": tracks, "shots": shots,
                                                     "skeleton": SKELETON}, separators=(",", ":")))
    log(f"  postprocess: {summary}")
    return {"shots": shots, "tracks": tracks, "summary": summary}

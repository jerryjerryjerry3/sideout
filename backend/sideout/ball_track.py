"""Stage 3b: ball tracking from noisy candidates → smooth 2D track → 3D arcs.

Per shot (continuous footage between cuts):

1. **Filter** candidates: wrong size; *static* spots (painted dashes, logos,
   detected at the same place in many frames); low-confidence hits on shoes
   (bottom of a player box).
2. **Tracklets**: greedy frame-by-frame linking with a constant-velocity
   prediction and a speed-dependent gate.
3. **Selection**: the ball is one object, so pick the best set of
   non-overlapping tracklets (weighted interval scheduling). A tracklet's
   weight rewards length, detector confidence and motion; static or jittery
   tracklets get ~0.
4. **Gap filling**: gaps ≤ `max_gap` frames filled with a quadratic fit to the
   neighbouring observations (flight between two detections is ballistic).
5. **Kalman smoothing**: constant-acceleration Kalman filter + RTS smoother per
   contiguous run.
6. **Flight segments**: greedy split where a 2D quadratic stops fitting. A
   break is a touch, bounce or net hit, so these are contact candidates for
   Phase 5.
7. **3D arcs**: each segment is fitted with a ballistic 3D trajectory through
   the recovered camera (`camera.py`): ground position, height and landing
   point for the overhead view.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .camera import Camera

G = 9.81
ANCHOR_CONF = 0.7    # (classifier-rescored) confidence that counts as a real ball sighting
MIN_CONF = 0.35      # rescored candidates below this are dropped


# --------------------------------------------------------------------------- filtering

def filter_candidates(c: np.ndarray, shot_len: int, people_boxes: dict[int, np.ndarray] | None = None,
                      min_w: float = 4, max_w: float = 40, static_frac: float = 0.15,
                      cell: int = 8) -> np.ndarray:
    """c: (N,6) rows frame,cx,cy,w,h,conf for ONE shot. Returns kept rows."""
    if len(c) == 0:
        return c
    w = np.maximum(c[:, 3], c[:, 4])
    keep = (w >= min_w) & (w <= max_w) & (np.abs(c[:, 3] - c[:, 4]) < 0.6 * w + 2)
    # static spots: same cell hit in too many frames
    cx, cy = (c[:, 1] // cell).astype(int), (c[:, 2] // cell).astype(int)
    key = cx * 100000 + cy
    frames_per_key: dict[int, set] = {}
    for k, f in zip(key, c[:, 0].astype(int)):
        frames_per_key.setdefault(int(k), set()).add(f)
    # also merge with the 8-neighbourhood so 1-cell jitter still counts
    def nb_count(k):
        x, y = divmod(k, 100000)
        s = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                s |= frames_per_key.get((x + dx) * 100000 + (y + dy), set())
        return len(s)
    static_keys = {k for k in frames_per_key if nb_count(k) > static_frac * shot_len}
    keep &= ~np.isin(key, list(static_keys))
    # low-confidence hits on shoes
    if people_boxes is not None:
        for i in np.flatnonzero(keep):
            if c[i, 5] >= 0.3:
                continue
            b = people_boxes.get(int(c[i, 0]))
            if b is None or len(b) == 0:
                continue
            x, y = c[i, 1], c[i, 2]
            bh = b[:, 3] - b[:, 1]
            on_feet = (x > b[:, 0]) & (x < b[:, 2]) & (y > b[:, 3] - 0.2 * bh) & (y < b[:, 3] + 0.05 * bh)
            if on_feet.any():
                keep[i] = False
    return c[keep]


# --------------------------------------------------------------------------- tracklets

def build_tracklets(c: np.ndarray, max_miss: int = 4, gate: float = 25.0) -> list[np.ndarray]:
    """Greedy linking. Returns list of (n,6) arrays, one per tracklet."""
    if len(c) == 0:
        return []
    order = np.argsort(c[:, 0], kind="stable")
    c = c[order]
    frames = np.unique(c[:, 0].astype(int))
    active: list[dict] = []
    done: list[list[np.ndarray]] = []
    ptr = 0
    for f in frames:
        j0 = ptr
        while ptr < len(c) and int(c[ptr, 0]) == f:
            ptr += 1
        cand = c[j0:ptr]
        used = np.zeros(len(cand), bool)
        # predictions
        pairs = []
        for ti, t in enumerate(active):
            dt = f - t["last_f"]
            pred = t["pos"] + t["vel"] * dt
            g = gate + 0.6 * np.linalg.norm(t["vel"]) * dt
            d = np.linalg.norm(cand[:, 1:3] - pred, axis=1)
            for ci in np.flatnonzero(d < g):
                pairs.append((d[ci] / g - 0.2 * cand[ci, 5], ti, ci))
        taken_t = set()
        for _, ti, ci in sorted(pairs):
            if ti in taken_t or used[ci]:
                continue
            t = active[ti]
            dt = f - t["last_f"]
            newpos = cand[ci, 1:3]
            v = (newpos - t["pos"]) / dt
            t["vel"] = v if len(t["rows"]) == 1 else 0.6 * v + 0.4 * t["vel"]
            t["pos"], t["last_f"] = newpos, f
            t["rows"].append(cand[ci])
            taken_t.add(ti)
            used[ci] = True
        for ci in np.flatnonzero(~used):
            active.append({"pos": cand[ci, 1:3].copy(), "vel": np.zeros(2), "last_f": f, "rows": [cand[ci]]})
        still = []
        for t in active:
            if f - t["last_f"] > max_miss:
                done.append(t["rows"])
            else:
                still.append(t)
        active = still
    done.extend(t["rows"] for t in active)
    return [np.array(r) for r in done]


def tracklet_weight(t: np.ndarray, g_img: float = 1.3) -> float:
    """Score a tracklet: long, confident, moving and *ballistic*.

    g_img: expected downward image acceleration of a free ball (px/frame²),
    from the camera model (f·g / (distance·fps²)). Tracklets ≥ 8 frames are
    fitted with x(t), y(t) quadratics; a poor fit or an acceleration far from
    gravity (LED-board graphics slide sideways with ~0 acceleration; nothing
    free-flying accelerates upward) drives the weight to ~0.
    """
    n = len(t)
    if n < 3:
        return 0.0
    # Must be anchored by real detector hits (motion candidates carry conf
    # 0.12 and may only *extend* a detector-started track): moving hands,
    # faces and neon shoes look like a yellow blob too.
    anchors = int((t[:, 5] >= ANCHOR_CONF).sum())
    if anchors < max(1, n // 10):
        return 0.0
    disp = np.linalg.norm(t[-1, 1:3] - t[0, 1:3])
    path = np.linalg.norm(np.diff(t[:, 1:3], axis=0), axis=1).sum()
    if disp < 10 or path < 15:          # not moving → shoe at rest, logo, …
        return 0.0
    span = t[-1, 0] - t[0, 0] + 1
    fill = n / span
    phys = 1.0
    if n >= 8:
        T = t[:, 0] - t[0, 0]
        px, py = np.polyfit(T, t[:, 1], 2), np.polyfit(T, t[:, 2], 2)
        res = np.hypot(np.polyval(px, T) - t[:, 1], np.polyval(py, T) - t[:, 2])
        rms = float(np.sqrt((res ** 2).mean()))
        ay = 2 * py[0]
        # Multiple touches inside one tracklet break the fit, so be tolerant:
        # this only has to separate "ball-like" from "obviously not".
        phys = np.exp(-max(rms - 2.0, 0) / 4.0) * np.exp(-((ay - g_img) / (1.5 * g_img + 0.5)) ** 2)
        horizontal_slide = abs(t[-1, 2] - t[0, 2]) < 0.15 * abs(t[-1, 1] - t[0, 1]) and n > 15
        if horizontal_slide:
            phys *= 0.1
    else:
        straight = disp / max(path, 1e-6)
        phys = 0.3 + 0.5 * straight
    return float(n * (0.3 + t[:, 5].mean()) * phys * fill)


def select_tracklets(tracklets: list[np.ndarray], g_img: float = 1.3, max_speed_px: float = 45.0,
                     new_chain_cost: float = 3.0) -> list[np.ndarray]:
    """Pick the best *chain* of tracklets (one ball).

    DP over tracklets sorted by start: chain score = Σ weight − transition
    costs. A transition i→j needs j to start after i ends (≤2 frames overlap)
    and j's first position reachable from i's last at ≤ max_speed_px/frame.
    Starting a fresh chain costs `new_chain_cost`, so isolated false
    positives must be worth it on their own. Several chains are allowed (the
    ball leaves the frame); they just can't overlap in time.
    """
    items = [(t, tracklet_weight(t, g_img)) for t in tracklets]
    items = [(t, w) for t, w in items if w > 0.5]
    items.sort(key=lambda it: it[0][0, 0])
    n = len(items)
    if n == 0:
        return []
    best = np.zeros(n)
    back = np.full(n, -1)
    for j in range(n):
        tj, wj = items[j]
        best[j] = wj - new_chain_cost
        f0 = tj[0, 0]
        for i in range(j):
            ti, _ = items[i]
            gap = f0 - ti[-1, 0]
            if gap < -2:
                continue
            dist = float(np.linalg.norm(tj[0, 1:3] - ti[-1, 1:3]))
            if gap > 0 and dist > 20 + max_speed_px * gap:
                continue
            if gap <= 0 and dist > 25:
                continue
            # chaining only across short gaps; longer gaps are a new chain anyway
            cost = 0.02 * dist + (0.1 * gap if gap > 0 else 1.0)
            if gap > 45:
                cost = new_chain_cost
            cand = best[i] + wj - cost
            if cand > best[j]:
                best[j], back[j] = cand, i
    # Collect the globally best set of non-overlapping chains: greedily take the
    # best chain end, then exclude its frames, repeat.
    chosen: list[np.ndarray] = []
    used = np.zeros(n, bool)
    taken_spans: list[tuple[float, float]] = []
    for j in np.argsort(-best):
        if best[j] <= 0 or used[j]:
            continue
        chain = []
        k = j
        while k >= 0 and not used[k]:
            chain.append(k)
            k = back[k]
        if not chain:
            continue
        lo = min(items[k_][0][0, 0] for k_ in chain)
        hi = max(items[k_][0][-1, 0] for k_ in chain)
        if any(not (hi < a or lo > b) for a, b in taken_spans):
            continue
        taken_spans.append((lo, hi))
        for k_ in chain:
            used[k_] = True
            chosen.append(items[k_][0])
    chosen.sort(key=lambda t: t[0, 0])
    # trim tiny overlaps between consecutive chosen tracklets
    out = []
    for t in chosen:
        if out and t[0, 0] <= out[-1][-1, 0]:
            t = t[t[:, 0] > out[-1][-1, 0]]
            if len(t) == 0:
                continue
        out.append(t)
    return out


def recover_between(tracklets: list[np.ndarray], chosen: list[np.ndarray], g_img: float = 1.3,
                    max_speed_px: float = 45.0, link: int = 45) -> list[np.ndarray]:
    """Second pass: fill the gaps between chosen tracklets with shorter sightings.

    The first pass wants long, clean flights, so it drops the few frames the ball is seen
    between two quick touches. In a gap there's no competing flight, so less evidence is
    enough: a run of confident, moving, smooth sightings that the ball could have reached
    from the flights around it. Picks the best non-overlapping set (weighted intervals)."""
    spans = [(t[0, 0], t[-1, 0], t[0, 1:3], t[-1, 1:3]) for t in chosen]

    def reachable(end_f, end_xy, start_f, start_xy):
        gap = start_f - end_f
        return gap > link or (gap > 0 and np.linalg.norm(np.asarray(start_xy) - end_xy) <= 20 + max_speed_px * gap)

    cands = []
    for t in tracklets:
        n = len(t)
        # checked by eye on 40 random recovered spots: 39 right. Looser (3 / 0.45 / 1) adds 1%
        # coverage, half of it neon shoes.
        if n < 4 or t[:, 5].mean() < 0.55 or (t[:, 5] >= ANCHOR_CONF).sum() < 2:
            continue
        a, b = t[0, 0], t[-1, 0]
        if any(a <= q and b >= p for p, q, _, _ in spans):
            continue
        step = np.diff(t[:, 1:3], axis=0) / np.diff(t[:, 0])[:, None]
        speed = np.linalg.norm(step, axis=1)
        disp = np.linalg.norm(t[-1, 1:3] - t[0, 1:3])
        if np.median(speed) < 1.5 or disp < 12:                    # a shoe, a logo, a held ball
            continue
        T = t[:, 0] - a
        deg = 2 if n >= 5 else 1
        rms = np.sqrt(sum(((np.polyval(np.polyfit(T, t[:, k], deg), T) - t[:, k]) ** 2).mean() for k in (1, 2)))
        if rms > 6 + 0.1 * disp:
            continue
        before = max((s for s in spans if s[1] < a), key=lambda s: s[1], default=None)
        after = min((s for s in spans if s[0] > b), key=lambda s: s[0], default=None)
        if (before and not reachable(before[1], before[3], a, t[0, 1:3])) or \
                (after and not reachable(b, t[-1, 1:3], after[0], after[2])):
            continue
        cands.append((t, n * float(t[:, 5].mean()) * np.exp(-rms / 6) - 1.0))
    cands.sort(key=lambda c: c[0][-1, 0])
    best, back = np.zeros(len(cands)), np.full(len(cands), -1)
    for j, (t, w) in enumerate(cands):
        best[j] = w
        for i in range(j - 1, -1, -1):
            u = cands[i][0]
            if u[-1, 0] < t[0, 0] and best[i] + w > best[j] and reachable(u[-1, 0], u[-1, 1:3], t[0, 0], t[0, 1:3]):
                best[j], back[j] = best[i] + w, i
            if t[0, 0] - u[-1, 0] > 600:
                break
    out, used = [], set()
    for j in np.argsort(-best):                                    # separate gaps give separate chains
        chain, k = [], int(j)
        while k >= 0 and k not in used:
            chain.append(k)
            k = back[k]
        for k in chain:
            t = cands[k][0]
            if cands[k][1] > 0 and all(t[-1, 0] < o[0, 0] or t[0, 0] > o[-1, 0] for o in out):
                out.append(t)
            used.add(k)
    return out


def dynamic_region_mask(c: np.ndarray, shot_len: int, cell: int = 16, frac: float = 0.06) -> np.ndarray:
    """Boolean keep-mask: drop candidates in cells that fire in > frac of the
    shot's frames (LED boards, scoreboard animations)."""
    if len(c) == 0:
        return np.zeros(0, bool)
    key = (c[:, 1] // cell).astype(int) * 10000 + (c[:, 2] // cell).astype(int)
    frames: dict[int, set] = {}
    for k, f in zip(key, c[:, 0].astype(int)):
        frames.setdefault(int(k), set()).add(f)
    busy = {k for k, v in frames.items() if len(v) > frac * shot_len}
    return ~np.isin(key, list(busy))


# --------------------------------------------------------------------------- gaps + Kalman

def fill_gaps(obs: dict[int, tuple[float, float, float]], max_gap: int = 12, ctx: int = 6):
    """obs: frame → (x, y, conf). Returns frame → (x, y, conf, interpolated)."""
    fs = sorted(obs)
    out = {f: (*obs[f], False) for f in fs}
    for a, b in zip(fs, fs[1:]):
        gap = b - a - 1
        if gap <= 0 or gap > max_gap:
            continue
        left = [f for f in fs if a - 3 * ctx <= f <= a][-ctx:]
        right = [f for f in fs if b <= f <= b + 3 * ctx][:ctx]
        pts = left + right
        T = np.array(pts, float)
        X = np.array([obs[f][0] for f in pts])
        Y = np.array([obs[f][1] for f in pts])
        deg = 2 if len(pts) >= 4 else 1
        px, py = np.polyfit(T, X, deg), np.polyfit(T, Y, deg)
        cbase = min(obs[a][2], obs[b][2])
        for f in range(a + 1, b):
            decay = 1.0 - 0.5 * min(f - a, b - f) / (gap / 2 + 1)
            out[f] = (float(np.polyval(px, f)), float(np.polyval(py, f)), float(cbase * decay), True)
    return out


def kalman_smooth(z: np.ndarray, q: float = 30.0, r: float = 2.0) -> np.ndarray:
    """Constant-acceleration Kalman filter + RTS smoother, per axis.
    z: (n,2) consecutive-frame positions (px). q: accel noise (px/frame³ scale)."""
    n = len(z)
    if n < 3:
        return z.copy()
    F = np.array([[1, 1, 0.5], [0, 1, 1], [0, 0, 1.0]])
    Q = q * np.array([[1 / 20, 1 / 8, 1 / 6], [1 / 8, 1 / 3, 1 / 2], [1 / 6, 1 / 2, 1.0]]) * 1e-2
    Hm = np.array([[1.0, 0, 0]])
    out = np.zeros_like(z, float)
    for ax in range(2):
        x = np.array([z[0, ax], z[1, ax] - z[0, ax], 0.0])
        P = np.eye(3) * 50
        xs, Ps, xp, Pp = [], [], [], []
        for k in range(n):
            if k > 0:
                x = F @ x
                P = F @ P @ F.T + Q
            xp.append(x.copy())
            Pp.append(P.copy())
            S = Hm @ P @ Hm.T + r
            K = P @ Hm.T / S
            x = x + (K * (z[k, ax] - Hm @ x)).ravel()
            P = (np.eye(3) - K @ Hm) @ P
            xs.append(x.copy())
            Ps.append(P.copy())
        for k in range(n - 2, -1, -1):
            C = Ps[k] @ F.T @ np.linalg.inv(Pp[k + 1])
            xs[k] = xs[k] + C @ (xs[k + 1] - xp[k + 1])
            Ps[k] = Ps[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
        out[:, ax] = [s[0] for s in xs]
    return out


# --------------------------------------------------------------------------- segments + 3D

def split_flights(t: np.ndarray, xy: np.ndarray, thr_px: float = 2.5, min_len: int = 5) -> list[tuple[int, int]]:
    """Greedy split of one contiguous run into quadratic (ballistic) pieces.
    Returns [(i0, i1)] index ranges (inclusive); neighbours share the break index."""
    n = len(t)
    segs, i = [], 0
    while i < n - 1:
        j = min(i + min_len, n - 1)
        last_ok = j
        while j < n:
            T = t[i:j + 1] - t[i]
            if len(T) >= 4:
                px, py = np.polyfit(T, xy[i:j + 1, 0], 2), np.polyfit(T, xy[i:j + 1, 1], 2)
                res = np.hypot(np.polyval(px, T) - xy[i:j + 1, 0], np.polyval(py, T) - xy[i:j + 1, 1])
                if np.sqrt((res ** 2).mean()) > thr_px or res[-1] > 3 * thr_px:
                    break
            last_ok = j
            j += 1
        segs.append((i, last_ok))
        if last_ok >= n - 1:
            break
        i = last_ok
    return segs


def fit_arc_3d(cam: Camera, t_s: np.ndarray, uv: np.ndarray) -> dict | None:
    """Ballistic 3D fit p(t) = p0 + v0 t + ½ g t² to 2D observations.
    Returns {p0, v0, rms_px} or None when the fit is implausible."""
    if len(t_s) < 6:
        return None
    t = t_s - t_s[0]
    # init: assume the ball starts/ends ~2.5 m high along the first/last ray
    p_a = cam.point_at_height(uv[0], 2.5)
    p_b = cam.point_at_height(uv[-1], 2.5)
    dur = max(t[-1], 1e-3)
    v0 = (p_b - p_a) / dur + np.array([0, 0, 0.5 * G * dur])
    x0 = np.concatenate([p_a, v0])
    gvec = np.array([0, 0, -G])

    def resid(p):
        P = p[:3] + np.outer(t, p[3:]) + 0.5 * np.outer(t ** 2, gvec)
        r = (cam.project(P) - uv).ravel()
        # soft physical priors: stay above the floor (−0.2 m slack)
        below = np.minimum(P[:, 2] + 0.2, 0) * 50
        return np.concatenate([r, below])

    try:
        sol = least_squares(resid, x0, loss="soft_l1", f_scale=3.0, max_nfev=200)
    except Exception:
        return None
    p0, v = sol.x[:3], sol.x[3:]
    P = p0 + np.outer(t, v) + 0.5 * np.outer(t ** 2, gvec)
    rms = float(np.sqrt(((cam.project(P) - uv) ** 2).sum(1).mean()))
    plausible = (rms < 4.0 and P[:, 2].min() > -0.5 and P[:, 2].max() < 18 and
                 -6 < P[:, 0].min() and P[:, 0].max() < 15 and -12 < P[:, 1].min() and P[:, 1].max() < 30 and
                 np.linalg.norm(v) < 45)
    if not plausible:
        return None
    return {"p0": p0, "v0": v, "rms_px": rms, "t0": float(t_s[0])}


def track_shot(cands: np.ndarray, shot_start: int, shot_end: int, fps: float, cam: Camera,
               people_boxes=None, recover: bool = True) -> dict:
    """Full ball pipeline for one shot. Returns per-frame records + segments."""
    c = cands[(cands[:, 0] >= shot_start) & (cands[:, 0] < shot_end)]
    c = c[c[:, 5] >= MIN_CONF]
    c = filter_candidates(c, shot_end - shot_start, people_boxes)
    c = c[dynamic_region_mask(c, shot_end - shot_start)]
    g_img = cam.f * G / (float(np.linalg.norm(cam.center - [4.5, 9.0, 0.0])) * fps ** 2)
    tracklets = build_tracklets(c)
    chosen = select_tracklets(tracklets, g_img=g_img)
    if recover:
        chosen = sorted(chosen + recover_between(tracklets, chosen, g_img), key=lambda t: t[0, 0])
    obs = {}
    for tr in chosen:
        for r in tr:
            obs[int(r[0])] = (float(r[1]), float(r[2]), float(r[5]))
    filled = fill_gaps(obs)
    frames = sorted(filled)
    # contiguous runs
    runs, cur = [], []
    for f in frames:
        if cur and f != cur[-1] + 1:
            runs.append(cur)
            cur = []
        cur.append(f)
    if cur:
        runs.append(cur)
    per_frame: dict[int, dict] = {}
    segments = []
    for run in runs:
        z = np.array([[filled[f][0], filled[f][1]] for f in run])
        sm = kalman_smooth(z) if len(run) >= 3 else z
        t = np.array(run, float)
        for k, f in enumerate(run):
            per_frame[f] = {"image_xy": [round(float(sm[k, 0]), 1), round(float(sm[k, 1]), 1)],
                            "confidence": round(filled[f][2], 3), "visible": not filled[f][3],
                            "interpolated": filled[f][3]}
        for i0, i1 in split_flights(t, sm) if len(run) >= 6 else [(0, len(run) - 1)]:
            seg = {"start": run[i0], "end": run[i1]}
            fit = fit_arc_3d(cam, t[i0:i1 + 1] / fps, sm[i0:i1 + 1])
            if fit is not None:
                seg.update({"p0": fit["p0"].round(3).tolist(), "v0": fit["v0"].round(3).tolist(),
                            "rms_px": round(fit["rms_px"], 2)})
                tt = t[i0:i1 + 1] / fps - fit["t0"]
                P = fit["p0"] + np.outer(tt, fit["v0"]) + 0.5 * np.outer(tt ** 2, [0, 0, -G])
                for k, f in enumerate(run[i0:i1 + 1]):
                    per_frame[f]["world"] = [round(float(v), 2) for v in P[k]]
                    per_frame[f]["court_xy"] = [round(float(P[k, 0]), 2), round(float(P[k, 1]), 2)]
                    per_frame[f]["height_m"] = round(float(P[k, 2]), 2)
                seg["speed_kmh"] = round(float(np.linalg.norm(fit["v0"])) * 3.6, 1)
            segments.append(seg)
    return {"frames": per_frame, "segments": segments, "n_candidates": int(len(c)),
            "n_tracklets_chosen": len(chosen)}

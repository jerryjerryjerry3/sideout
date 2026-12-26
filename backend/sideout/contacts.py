"""Touch detection: the ball reaches a player's skeleton AND its path changes.

The ball is only tracked for part of a rally, and it's usually lost exactly when it's
touched (hidden by hands and bodies). So touches are looked for in two places:

* inside a tracked stretch: the ball's velocity jumps by more than gravity explains,
  while it is within reach of somebody's arms, head or body ("bend");
* where a stretch ends or begins: the path is extended a few frames into the gap to see
  whether it runs into a skeleton. If the ball comes out on a different path it was
  touched ("gap"). If it isn't seen again soon the change can't be checked, so only a
  clear hit on the arms/head counts, at low confidence ("edge").

Distances and speeds are scaled by the player's height in pixels, so near and far court
are treated alike.
"""
from __future__ import annotations

import numpy as np

PLAYER_M = 1.9              # typical height, to turn pixels into metres near a player
MIN_DV = 3.5                # m/s of velocity change that isn't gravity
REACH = 0.28                # ball-to-limb distance, in player heights
REACH_EDGE = 0.17           # stricter when the change of path can't be seen
MAX_GAP_S = 0.5             # both sides of a gap this short are compared
MAX_MISS = 0.6              # how far apart (player heights) the two extended paths may meet
LOOK = 7                    # frames a path is extended into a gap
NMS_S = 0.23
# COCO keypoints: forearms + upper arms, head, then torso/legs (digs off the body or feet)
ARMS = [(7, 9), (8, 10), (5, 7), (6, 8)]
BODY = [(5, 11), (6, 12), (5, 6), (11, 13), (12, 14), (13, 15), (14, 16)]


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = np.clip((p - a) @ ab / max(ab @ ab, 1e-6), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def limb_distance(p, player) -> tuple[float, float, float]:
    """(distance to arms/head, distance to the rest of the body, player height px); distances in heights."""
    x1, y1, x2, y2 = player[2:6]
    h = max(y2 - y1, 10.0)
    p = np.asarray(p, float)
    # far outside the box (with raised arms allowed for): skip the limb maths
    if not (x1 - h * .5 <= p[0] <= x2 + h * .5 and y1 - h * .6 <= p[1] <= y2 + h * .3):
        return 9.9, 9.9, h
    if len(player) < 12:
        d = np.hypot(max(x1 - p[0], 0, p[0] - x2), max(y1 - p[1], 0, p[1] - y2)) / h
        return 9.9, d + .1, h
    kp, kc = np.array(player[10], float).reshape(17, 2), np.array(player[11]) / 100
    arm = [9.9]
    for a, b in ARMS:
        if kc[a] > .3 and kc[b] > .3:
            end = kp[b] + (kp[b] - kp[a]) * (.55 if b in (9, 10) else 0)      # hands reach past the wrist
            arm.append(_seg_dist(p, kp[a], end) / h)
    arm += [float(np.linalg.norm(p - kp[j])) / h for j in (0, 9, 10) if kc[j] > .3]
    body = [9.9] + [_seg_dist(p, kp[a], kp[b]) / h for a, b in BODY if kc[a] > .3 and kc[b] > .3]
    return min(arm), min(body), h


def closest_player(p, players, reach: float = REACH):
    """(player, score 0-1, height px) or (None, 0, 0). The body needs a closer ball than the arms."""
    best = (None, 0.0, 0.0)
    for pl in players:
        arm, body, h = limb_distance(p, pl)
        s = max(1 - arm / reach, .8 * (1 - body / (reach * .6)))
        if s > best[1]:
            best = (pl, float(s), h)
    return best


def find_serve(ball_frames: dict, tracks, start: int, end: int, fps: float, side: str | None) -> dict | None:
    """The serve: the last time the server has the ball before it leaves for good.

    Until then the server bounces, holds and tosses it, which looks like touches (also by
    players the camera sees in front of it). `side`: "far"/"near" end of the serving team.
    Returns {frame, xy, player, score} or None if nobody behind the end line had the ball.
    """
    last, away = None, 0
    for f in range(start, end + 1):
        b = ball_frames.get(str(f))
        if not b:
            continue
        has = None
        for p in tracks(f):
            cy, h = p[8], max(p[5] - p[3], 10.0)
            if not ((side != "near" and cy < 0.4) or (side != "far" and cy > 17.6)):
                continue
            x = (p[2] + p[4]) / 2
            # beside or in front of the body, or up to a jump serve's reach above the head
            if abs(b[0] - x) < .65 * h and p[3] - .5 * h < b[1] < p[5] + .1 * h:
                has = (f, b[:2], p)
                break
        if has:
            last, away = has, 0
        elif last:
            away += 1
            # seen elsewhere for a while (a toss comes back, a serve doesn't)
            if away >= .35 * fps and f - last[0] > 1.5 * fps:
                break
    # late in the clip it's somebody picking the ball up, or a dig from behind the end line
    if last is None or last[0] - start > .6 * (end - start):
        return None
    return {"frame": int(last[0]), "xy": [float(v) for v in last[1]], "player": last[2], "score": 0.75, "dv": None, "kind": "serve"}


def _runs(fs: list[int]) -> list[tuple[int, int]]:
    out, a = [], 0
    for i in range(1, len(fs) + 1):
        if i == len(fs) or fs[i] - fs[i - 1] > 2:
            out.append((a, i))
            a = i
    return out


def _vel(fs, xy, at_end: bool, g: float, n: int = 6):
    """(position, velocity px/frame) at one end of a piece of path, gravity taken out."""
    fs, xy = (fs[-n:], xy[-n:]) if at_end else (fs[:n], xy[:n])
    t = np.asarray(fs, float) - (fs[-1] if at_end else fs[0])
    y = xy[:, 1] - .5 * g * t ** 2
    A = np.c_[np.ones_like(t), t]
    cx, cy = np.linalg.lstsq(A, xy[:, 0], rcond=None)[0], np.linalg.lstsq(A, y, rcond=None)[0]
    return np.array([cx[0], cy[0]]), np.array([cx[1], cy[1]])


def hit_cues(ball_frames: dict, f: int, xy, player, fps: float) -> dict:
    """How the touch looks: where on the body the ball is met, and its path before and after (m/s)."""
    h = max(player[5] - player[3], 10.0)
    fs = [k for k in range(f - 7, f + 8) if str(k) in ball_frames]
    out = {"hit_h": round((player[5] - xy[1]) / h, 3), "up_in": None, "up_out": None, "speed_out": None}
    g, ms = 9.81 / fps ** 2 / PLAYER_M * h, fps * PLAYER_M / h
    pre, post = [k for k in fs if k <= f][-6:], [k for k in fs if k >= f][:6]
    if len(pre) >= 3:
        out["up_in"] = round(float(-_vel(pre, np.array([ball_frames[str(k)][:2] for k in pre], float), True, g)[1][1] * ms), 2)
    if len(post) >= 3:
        v = _vel(post, np.array([ball_frames[str(k)][:2] for k in post], float), False, g)[1] * ms
        out["up_out"], out["speed_out"] = round(float(-v[1]), 2), round(float(np.hypot(*v)), 2)
    return out


def detect(ball_frames: dict, tracks, start: int, end: int, fps: float) -> list[dict]:
    """[{frame, xy, player, score, dv, kind}] in time order."""
    fs = [f for f in range(start, end + 1) if str(f) in ball_frames]
    if not fs:
        return []
    xy = np.array([ball_frames[str(f)][:2] for f in fs], float)
    grav = 9.81 / fps ** 2 / PLAYER_M          # player heights per frame²
    ms = fps * PLAYER_M                         # (player heights per frame) → m/s
    hs = [p[5] - p[3] for f in fs[::15] for p in tracks(f)]
    h0 = float(np.median(hs)) if hs else 150.0
    found = []

    def add(f, p, reach, dv, kind, base):
        pl, s, h = closest_player(p, tracks(f), reach)
        if pl is not None:
            found.append({"frame": int(f), "xy": [float(p[0]), float(p[1])], "player": pl, "dv": float(dv) if dv is not None else None,
                          "kind": kind, "score": round(float(np.clip(base + .45 * s, 0, .95)), 3)})

    runs = [r for r in _runs(fs) if r[1] - r[0] >= 3]
    for a, b in runs:                                                  # touches inside a tracked stretch
        for i in range(a + 2, b - 2):
            f = fs[i]
            pl, s, h = closest_player(xy[i], tracks(f), REACH)
            if pl is None:
                continue
            g = grav * h
            _, v1 = _vel(fs[max(a, i - 5):i + 1], xy[max(a, i - 5):i + 1], True, g, 6)
            _, v2 = _vel(fs[i:min(b, i + 6)], xy[i:min(b, i + 6)], False, g, 6)
            dv = np.linalg.norm(v2 - v1) / h * ms
            if dv >= MIN_DV:
                add(f, xy[i], REACH, dv, "bend", .3 + .2 * min(dv / 12, 1))
    for n, (a, b) in enumerate(runs):                                  # touches where the ball is lost
        g = grav * h0
        p1, v1 = _vel(fs[a:b], xy[a:b], True, g)
        nxt = runs[n + 1] if n + 1 < len(runs) else None
        gap = fs[nxt[0]] - fs[b - 1] if nxt else 10 ** 6
        joined = False
        if nxt and gap <= MAX_GAP_S * fps:
            p2, v2 = _vel(fs[nxt[0]:nxt[1]], xy[nxt[0]:nxt[1]], False, g)
            free = p1 + v1 * gap + np.array([0, .5 * g * gap ** 2])    # where an untouched ball would be
            vfree = v1 + np.array([0, g * gap])
            dv = max(np.linalg.norm(v2 - vfree), np.linalg.norm(p2 - free) / gap) / h0 * ms
            joined = True
            if dv >= MIN_DV:
                best = None
                for t in range(gap + 1):                               # where do the two paths meet a player?
                    q1 = p1 + v1 * t + np.array([0, .5 * g * t * t])
                    u = t - gap
                    q2 = p2 + v2 * u + np.array([0, .5 * g * u * u])
                    q = (q1 * (gap - t) + q2 * t) / gap if gap else q1
                    f = fs[b - 1] + t
                    _, s, _ = closest_player(q, tracks(f), REACH)
                    miss = np.linalg.norm(q1 - q2) / h0
                    c = s - .3 * min(miss, 2)
                    if s > 0 and miss <= MAX_MISS and (best is None or c > best[0]):
                        best = (c, f, q)
                if best:
                    add(best[1], best[2], REACH, dv, "gap", .22 + .15 * min(dv / 12, 1))
        for side in ("end", "start"):
            if (side == "end" and joined) or (side == "start" and n > 0 and fs[a] - fs[runs[n - 1][1] - 1] <= MAX_GAP_S * fps):
                continue
            if b - a < 5:
                continue
            p, v = (p1, v1) if side == "end" else _vel(fs[a:b], xy[a:b], False, g)
            best = None
            for t in range(LOOK + 1):
                u = t if side == "end" else -t
                q = p + v * u + np.array([0, .5 * g * u * u])
                f = (fs[b - 1] if side == "end" else fs[a]) + u
                _, s, _ = closest_player(q, tracks(f), REACH_EDGE)
                s -= .04 * t
                if s > 0 and (best is None or s > best[0]):
                    best = (s, f, q)
            if best:
                add(best[1], best[2], REACH_EDGE, None, "edge", .12)
    # one touch = one mark: keep the best within a quarter second
    out = []
    for c in sorted(found, key=lambda c: -c["score"]):
        if all(abs(c["frame"] - o["frame"]) >= NMS_S * fps for o in out):
            out.append(c)
    return sorted(out, key=lambda c: c["frame"])

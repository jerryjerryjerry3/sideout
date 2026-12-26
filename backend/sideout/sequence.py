"""Naming the touches of a rally: what each one looks like + what usually follows what.

Counting "first touch = pass, second = set" breaks as soon as one touch is missed, since
every later label shifts. Here each touch is scored on how it looks (where on the body the
ball is met, where it goes, how near the net), each pair of neighbours on how likely that
order is, with a cost instead of a ban for orders that need a missed touch in between, and
the best whole sequence wins (Viterbi). Confidence is the share of all sequences that agree.

The look of each action is (typical value, spread); typical values were set from volleyball
knowledge and checked against hand-corrected touches. A cue that couldn't be measured is skipped.
"""
from __future__ import annotations

import numpy as np

STATES = ["serve", "pass", "set", "attack", "block", "freeball", "overpass"]
# hit_h: ball height on the body (0 feet, 1 top of the head); up_out / speed_out: m/s after; net: metres from it
LOOKS = {
    "serve": {},
    "pass": {"hit_h": (.75, .22), "up_out": (6, 3.5), "net": (5.5, 3)},
    "set": {"hit_h": (1.07, .13), "up_out": (3.5, 2.2), "speed_out": (4.5, 2.5), "net": (2.5, 2.5)},
    "attack": {"hit_h": (1.12, .16), "up_out": (-1.5, 4), "speed_out": (10, 4), "net": (3, 2.2)},
    "block": {"hit_h": (1.12, .15), "up_out": (0, 4), "net": (.9, 1.2)},
    "freeball": {"hit_h": (.95, .3), "up_out": (5, 3), "speed_out": (6, 3), "net": (5, 2.5)},
    "overpass": {"hit_h": (.8, .25), "up_out": (5, 3), "speed_out": (6, 3), "net": (5, 3)},
}
PRIOR = {"block": -.6, "freeball": -.8, "overpass": -1.6}
NO = -9.0
SOFT = .45
START = {"pass": -.5, "set": -1.3, "attack": -2.2, "block": -2.6, "freeball": -3, "overpass": -2, "serve": NO}
SAME = {    # next touch by the same team
    "serve": {"pass": -2.5, "block": -1.8, "set": -3, "attack": -3.2},
    "pass": {"set": 0, "attack": -1.3, "freeball": -1.3, "pass": -2.5},
    "set": {"attack": 0, "freeball": -.6, "set": -2.6, "pass": -2.8},
    "attack": {"pass": -1.6, "set": -2.8, "attack": -3, "block": -2.5},
    "block": {"pass": 0, "set": -1.5, "attack": -2.5, "block": -3},
    "freeball": {"pass": -3, "set": -3.5, "block": -3, "attack": -3.5},
    "overpass": {"pass": -3, "set": -3.5, "block": -3, "attack": -3.5},
}
OTHER = {   # next touch by the other team
    "serve": {"pass": 0, "overpass": 0, "set": -1.2, "attack": -2.2},
    "pass": {"pass": -2.4, "block": -2.2, "set": -3, "attack": -3},
    "set": {"pass": -1, "block": -.8, "set": -2.4, "attack": -3, "overpass": -1},
    "attack": {"pass": 0, "block": -.2, "set": -1.4, "attack": -2.8, "overpass": 0},
    "block": {"pass": 0, "set": -1.5, "attack": -2, "overpass": 0, "block": -2.5},
    "freeball": {"pass": 0, "set": -1.2, "attack": -1.8, "overpass": 0},
    "overpass": {"pass": 0, "set": -1.2, "attack": -1, "block": -1.5, "overpass": 0},
}


def _look(c: dict, s: str) -> float:
    out = PRIOR.get(s, 0.0)
    speed = c.get("speed_out")
    if speed is None and c.get("out_speed_kmh") is not None:
        speed = c["out_speed_kmh"] / 3.6
    cues = {"hit_h": c.get("hit_h"), "up_out": c.get("up_out"), "speed_out": speed, "net": c.get("dist_net")}
    for k, (mu, sd) in LOOKS[s].items():
        if cues[k] is not None:
            # capped: one badly measured cue mustn't overrule everything else
            out += max(-.5 * ((cues[k] - mu) / sd) ** 2, -3.0)
    return out


def _step(a: dict, b: dict, sa: str, sb: str, fps: float) -> float:
    known = a.get("team") and b.get("team")
    if sb == "serve":
        return NO
    if not known:
        return max(SAME[sa].get(sb, NO), OTHER[sa].get(sb, NO)) - .3
    v = (SAME if a["team"] == b["team"] else OTHER)[sa].get(sb, NO)
    if sb == "block" and sa == "attack" and b["frame"] - a["frame"] > .7 * fps:
        v -= 2.5                                   # a block comes right after the attack
    return v


def decode(contacts: list[dict], can_serve: bool, fps: float) -> list[tuple[str, float]]:
    """[(state, confidence 0-1)] for each contact."""
    n, K = len(contacts), len(STATES)
    if not n:
        return []
    E = np.array([[_look(c, s) for s in STATES] for c in contacts])
    first = np.array([(3.0 if can_serve else NO) if s == "serve" else START[s] for s in STATES])
    T = [np.array([[_step(contacts[i], contacts[i + 1], a, b, fps) for b in STATES] for a in STATES]) for i in range(n - 1)]
    best, back = first + E[0], []
    for i in range(1, n):
        m = best[:, None] + T[i - 1]
        back.append(m.argmax(0))
        best = m.max(0) + E[i]
    # confidence: same scores, softened (the cues aren't independent, so they overstate it)
    E, T, F = E * SOFT, [t * SOFT for t in T], [(first + E[0]) * SOFT]
    for i in range(1, n):
        F.append(np.logaddexp.reduce(F[-1][:, None] + T[i - 1], axis=0) + E[i])
    B = [np.zeros(K)]
    for i in range(n - 2, -1, -1):
        B.append(np.logaddexp.reduce(T[i] + (E[i + 1] + B[-1])[None, :], axis=1))
    B.reverse()
    path = [int(best.argmax())]
    for bk in reversed(back):
        path.append(int(bk[path[-1]]))
    path.reverse()
    out = []
    for i, k in enumerate(path):
        p = F[i] + B[i]
        out.append((STATES[k], float(np.exp(p[k] - np.logaddexp.reduce(p)))))
    return out

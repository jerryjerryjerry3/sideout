"""Stage 5: contact detection + action classification → play-by-play events.

Contacts
--------
Found in contacts.py: the ball reaches a player's skeleton and its path changes,
including across the short gaps where the ball is hidden by the touch itself.

Actions (every label has a confidence)
--------------------------------------
sequence.py names the touches of a rally together, from how each one looks (where on the
body the ball is met, where it goes next, distance to the net) and what usually follows
what. action_model.py can take over once it has learned enough from corrections.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .court import NET_Y
from .stage_rallies import TrackIndex
from .stats import live
from .action_model import (apply, build_features, load, load_corrections, rally_corrections,
                           save_corrections, status)
from .contacts import closest_player, detect, find_serve, hit_cues
from .sequence import decode

L_WR, R_WR, NOSE = 9, 10, 0
TOL = 7                      # frames: how far a correction may sit from the touch it's about
SERVE_TOL_S = 2.0
SETTER_TARGET = {"far": (6.0, NET_Y - 1.0), "near": (3.0, NET_Y + 1.0)}  # right-front, near the net


def arms_up(p) -> bool:
    kp = np.array(p[10]).reshape(17, 2)
    kc = np.array(p[11]) / 100
    if kc[NOSE] < 0.3:
        return False
    ups = [kp[j][1] < kp[NOSE][1] for j in (L_WR, R_WR) if kc[j] > 0.3]
    return len(ups) > 0 and all(ups)


def ball_velocity(ball: dict, f: int, fps: float, k: int = 4):
    """Post-contact image velocity (px/s) and, if available, 3D speed (km/h)."""
    fr = ball["frames"]
    a, b = fr.get(str(f)), fr.get(str(f + k))
    if not a or not b:
        return None, None, None
    v = np.array([b[0] - a[0], b[1] - a[1]]) * fps / k
    spd3 = None
    if a[4] is not None and b[4] is not None and a[6] is not None and b[6] is not None:
        d = np.array([b[4] - a[4], b[5] - a[5], b[6] - a[6]]) * fps / k
        spd3 = float(np.linalg.norm(d)) * 3.6
    return v, spd3, (b[6] - a[6]) * fps / k if (a[6] is not None and b[6] is not None) else None


def classify_rally(contacts: list[dict], serving_team: str | None, fps: float) -> list[dict]:
    """Name the touches of one rally (see sequence.py)."""
    named = decode(contacts, bool(contacts) and looks_like_server(contacts[0], serving_team), fps)
    events, received = [], False          # received: has the team that isn't serving played the ball yet?
    for i, (c, (s, p)) in enumerate(zip(contacts, named)):
        if serving_team:
            first = not received and c["team"] != serving_team
            received |= c["team"] not in (serving_team, None)
        else:
            first = i == 0 or (i == 1 and named[0][0] == "serve")
        action = ("reception" if first else "dig") if s == "pass" else s
        fast = (c.get("out_speed_kmh") or 0) >= 40 or (c.get("speed_out") or 0) >= 8 or (c.get("out_vz") or 0) < -4
        events.append({**c, "action": action, "subtype": ("spike" if fast else "tip") if s == "attack" else None,
                       "confidence": round(float(.45 * c["attr_conf"] + .55 * p), 2)})
    return events


def rate_receptions(events: list[dict]) -> None:
    """0-3 pass rating from where the next teammate touch happened."""
    for i, e in enumerate(events):
        if e["action"] != "reception":
            continue
        nxt = events[i + 1] if i + 1 < len(events) else None
        if nxt is None or nxt["team"] != e["team"]:
            e["rating"] = 0 if nxt is None else 1    # shanked / straight back over
            continue
        side = e.get("side")
        tgt = SETTER_TARGET.get(side or "near")
        if nxt.get("court_xy") is None:
            e["rating"] = 2
            continue
        d = float(np.hypot(nxt["court_xy"][0] - tgt[0], nxt["court_xy"][1] - tgt[1]))
        e["rating"] = 3 if d < 2.0 else 2 if d < 4.0 else 1


def end_of_rally(events: list[dict], rally: dict) -> tuple[str | None, str, float]:
    """(winner, end_reason, confidence). Uses the OCR winner when available."""
    w = rally.get("winner")
    events = live(events)
    if not events:
        return w, "unknown", 0.2
    last = events[-1]
    lt, la = last["team"], last["action"]
    if w is None:
        # inference: the team that sent the last ball wins if it was an attack,
        # serve or freeball (landed in); otherwise its touch was an error.
        if la in ("attack", "serve", "freeball", "block"):
            w, conf = lt, 0.45
        else:
            w, conf = ({"A": "B", "B": "A"}.get(lt), 0.4) if lt else (None, 0.0)
    else:
        conf = 0.9
    if la == "serve":
        reason = "ace" if w == lt else "service error"
    elif la == "attack":
        reason = "kill" if w == lt else "attack error"
    elif la == "block":
        reason = "block point" if w == lt else "block out"
    elif w == lt:
        reason = "ball landed in"
    else:
        reason = f"{la} error"
    return w, reason, conf


class Context:
    """What's needed to analyze any rally of a match."""

    def __init__(self, match, out_dir: Path):
        self.fps = match.match.fps
        self.ball = json.loads((out_dir / "ball.json").read_text())
        self.tracks = TrackIndex(out_dir / "tracks")
        self.shots = {s.id: s for s in match.shots}


def make_contact(ctx: Context, shot, f: int, xy, player, score: float) -> dict:
    """Everything the rules and the learned model need to know about one touch."""
    v, spd, vz = ball_velocity(ctx.ball, f, ctx.fps)
    c = {"frame": int(f), "player_track": None, "team": None, "attr_conf": score, "court_xy": None, "side": None,
         "dist_net": None, "arms_up": False, "behind_end": False,
         "out_speed_kmh": round(spd, 1) if spd else None, "out_vz": round(vz, 2) if vz is not None else None,
         "ball_xy": list(xy) if xy is not None else None}
    if player is not None:
        cxy = [player[7], player[8]]
        side = "far" if cxy[1] < NET_Y else "near"
        # Court side decides the team (more reliable than jersey colour at the net)
        team = (shot.far_team if side == "far" else shot.near_team) if shot else player[1]
        if team != player[1]:
            c["attr_conf"] = score * 0.8
        c.update(player_track=int(player[0]), team=team, side=side, court_xy=[round(cxy[0], 2), round(cxy[1], 2)],
                 dist_net=round(abs(cxy[1] - NET_Y), 2), arms_up=arms_up(player),
                 behind_end=cxy[1] < -0.3 or cxy[1] > 18.3)
        if xy is not None:
            c.update(hit_cues(ctx.ball["frames"], f, xy, player, ctx.fps))
    return c


def pick_player(ctx: Context, f: int, xy=None, track: int | None = None, team: str | None = None, shot=None):
    """The player for a touch placed by hand: the one named, else the one nearest the click (or the ball)."""
    ps = ctx.tracks(f)
    if track is not None:
        hit = next((p for p in ps if int(p[0]) == track), None)
        if hit is not None:
            return hit
    if xy is None:
        b = ctx.ball["frames"].get(str(f))
        if not b:
            return None
        xy = b[:2]
    if team and shot:
        same = [p for p in ps if (shot.far_team if p[8] < NET_Y else shot.near_team) == team]
        ps = same or ps
    p, s, _ = closest_player(xy, ps, 0.6)
    if p is not None or not ps:
        return p
    return min(ps, key=lambda p: np.hypot(max(p[2] - xy[0], 0, xy[0] - p[4]), max(p[3] - xy[1], 0, xy[1] - p[5])))


def looks_like_server(c: dict, serving_team: str | None) -> bool:
    """On the serving side and at (or near: jump serves) the end line."""
    if c.get("is_serve") or (c.get("taught") or {}).get("action") == "serve":
        return True
    if serving_team and c["team"] != serving_team:
        return False
    if c.get("behind_end") or c.get("court_xy") is None:      # no position: can't rule it out
        return True
    return min(c["court_xy"][1], 18 - c["court_xy"][1]) < 2.0


def apply_corrections(ctx: Context, shot, contacts: list[dict], corrections: list[dict]):
    """Merge what you taught into the detected touches, before anything is classified.

    Each correction goes to the nearest detected touch (within TOL frames, one each).
    A touch you marked that the detector missed is created. Returns (touches, dead marks,
    corrections with their frame updated to the touch they belong to).
    """
    contacts, marks, updated = list(contacts), [], [dict(c) for c in corrections]
    free = {i for i in range(len(contacts))}
    def tol(c, x):      # a serve marked on the toss or a bounce still means this serve
        return SERVE_TOL_S * ctx.fps if c.get("action") == "serve" and x.get("is_serve") else TOL

    pairs = sorted((abs(contacts[i]["frame"] - c["frame"]), j, i) for j, c in enumerate(updated) for i in free
                   if not (c.get("added") and c.get("action") == "dead")
                   and abs(contacts[i]["frame"] - c["frame"]) <= tol(c, contacts[i]))
    done, drop = set(), set()
    for _, j, i in pairs:
        if j in done or i not in free:
            continue
        done.add(j)
        free.discard(i)
        c = updated[j]
        c["frame"] = contacts[i]["frame"]
        if c.get("deleted"):
            drop.add(i)
        else:
            contacts[i]["taught"] = c
    out = [c for i, c in enumerate(contacts) if i not in drop]
    for j, c in enumerate(updated):
        if j in done or c.get("deleted"):
            continue
        if c["action"] == "dead":
            marks.append(c)
            continue
        pl = pick_player(ctx, c["frame"], c.get("xy"), c.get("player_track"), c.get("team"), shot)
        b = ctx.ball["frames"].get(str(c["frame"]))
        c["added"] = True
        out.append({**make_contact(ctx, shot, c["frame"], c.get("xy") or (b[:2] if b else None), pl, 0.9), "taught": c})
    for c in out:
        if c.get("taught", {}).get("team"):
            c["team"] = c["taught"]["team"]
    return sorted(out, key=lambda c: c["frame"]), marks, updated


def analyze_rally(ctx: Context, rd: dict, corrections: list[dict]) -> tuple[dict, list[dict], int]:
    """(rally dict with events, its corrections re-aligned, number of touches detected)."""
    shot = ctx.shots.get(rd.get("shot"))
    srv = rd.get("serving_team")
    sside = {shot.far_team: "far", shot.near_team: "near"}.get(srv) if shot and srv else None
    serve = find_serve(ctx.ball["frames"], ctx.tracks, rd["start_frame"], rd["end_frame"], ctx.fps, sside)
    found = detect(ctx.ball["frames"], ctx.tracks, serve["frame"] if serve else rd["start_frame"], rd["end_frame"], ctx.fps)
    if serve:
        # the hit itself comes just after the ball was last beside the server
        hit = next((c for c in found if c["player"][0] == serve["player"][0] and c["frame"] - serve["frame"] < ctx.fps), None)
        serve = {**serve, "frame": hit["frame"], "xy": hit["xy"]} if hit else serve
        found = [serve] + [c for c in found if c["frame"] > serve["frame"] + 0.3 * ctx.fps]
    contacts = []
    for c in found:
        x = make_contact(ctx, shot, c["frame"], c["xy"], c["player"], c["score"])
        if c["kind"] == "serve":
            x["is_serve"] = True
            if srv:
                x["team"] = srv
        # one touch, two detections
        if contacts and x["player_track"] == contacts[-1]["player_track"] and x["frame"] - contacts[-1]["frame"] < 0.3 * ctx.fps:
            continue
        contacts.append(x)
    contacts, marks, updated = apply_corrections(ctx, shot, contacts, corrections)
    events = classify_rally(contacts, srv, ctx.fps)
    build_features(events, srv, ctx.fps, ctx.ball["frames"])
    for e in events:
        e["flagged"] = e["confidence"] < 0.5
        t = e.pop("taught", None)
        if t:
            e.update(action=t["action"], subtype=t.get("subtype") if t["action"] == "attack" else None,
                     edited=True, flagged=False, confidence=1.0, added=bool(t.get("added")))
        for k in ("attr_conf", "arms_up", "behind_end", "dist_net", "ball_xy", "is_serve",
                  "hit_h", "up_in", "up_out", "speed_out"):
            e.pop(k, None)
    events += [{"frame": c["frame"], "action": "dead", "team": None, "confidence": 1.0, "edited": True,
                "flagged": False, "added": True} for c in marks]
    events.sort(key=lambda e: e["frame"])
    rd["events"] = events
    if rd.get("winner_source") == "inferred":
        rd["winner"], rd["winner_source"] = None, None
    return rd, updated, len(found)


def finish_rally(rd: dict) -> None:
    """Pass ratings, how the rally ended and (if the scoreboard didn't say) who won it."""
    rate_receptions(live(rd["events"]))
    winner, rd["end_reason"], conf = end_of_rally(rd["events"], rd)
    rd["confidence"] = round(conf, 2)
    if rd.get("winner") is None and winner is not None and rd.get("scored", True):
        rd["winner"], rd["winner_source"] = winner, "inferred"


def rebuild_rally(match, rally, out_dir: Path):
    """Re-analyze one rally after a correction, so the touches around it are re-read too."""
    i = match.rallies.index(rally)
    rd, updated, _ = analyze_rally(Context(match, out_dir), rally.model_dump(),
                                   rally_corrections(load_corrections(out_dir), match.rallies, i))
    apply([rd], load())
    finish_rally(rd)
    match.rallies[i] = type(rally)(**rd)
    return match.rallies[i]


def run(match, out_dir: Path, log=print) -> dict:
    ctx = Context(match, out_dir)
    corrections = load_corrections(out_dir)
    out_rallies, kept, n_found, claimed = [], [], 0, set()
    for i, r in enumerate(match.rallies):
        mine = rally_corrections(corrections, match.rallies, i)
        claimed |= {id(c) for c in mine}
        rd, updated, n = analyze_rally(ctx, r.model_dump(), mine)
        out_rallies.append(rd)
        kept += updated
        n_found += n
    # corrections follow the touch they belong to, so they still match after a detector change
    save_corrections(out_dir, kept + [c for c in corrections if id(c) not in claimed])
    n_changed = apply(out_rallies, load())
    for rd in out_rallies:
        finish_rally(rd)
    summary = {"corrections": len(corrections), "relabelled_by_model": n_changed,
               "action_model": status().get("active", False), "touches_detected": n_found,
               "events": sum(len(r["events"]) for r in out_rallies),
               "flagged": sum(e["flagged"] for r in out_rallies for e in r["events"]),
               "by_action": {a: sum(e["action"] == a for r in out_rallies for e in r["events"])
                             for a in ("serve", "reception", "set", "attack", "block", "dig", "freeball", "overpass", "dead")}}
    log(f"  events: {summary}")
    return {"rallies": out_rallies, "summary": summary}

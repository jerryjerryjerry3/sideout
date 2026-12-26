"""Stage 6: stat sheet + heatmaps, computed only from rallies/events.

Pure functions over plain dicts so they're easy to unit test and re-run after
any manual edit in the UI (edit event → recompute → save).

Definitions (FIVB/NCAA-style):
* kill: attack that wins the rally directly. attack error: attack that loses
  the rally directly (out, net, blocked for a point). attempts: all attacks.
  hitting % = (kills - errors) / attempts.
* ace: serve that wins the rally directly; service error: serve that loses it.
* reception rating 0-3 (0 = error/ace against, 3 = perfect).
* dig: successful first touch on an attacked ball.
* block solo = 1 blocker on a block point; assist = ≥2 blockers (0.5 each
  for team totals in "total blocks").
* set assist: set immediately before a kill by a teammate.
* side-out % = rallies won when receiving / rallies received.
* point-scoring % = rallies won when serving / rallies served.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Optional

ACTIONS = ("serve", "reception", "set", "attack", "block", "dig", "freeball", "overpass")


def dead_event(events: list[dict]) -> Optional[dict]:
    """The event that marks the ball dead: a hand-placed mark first, else the first one
    that was taught or that the model is at least 50% sure of."""
    ds = [e for e in events if e["action"] == "dead" and (e.get("edited") or (e.get("confidence") or 0) >= 0.5)]
    return next((e for e in ds if e.get("added")), ds[0] if ds else None)


def live(events: Optional[list[dict]]) -> list[dict]:
    """The real touches: no dead-ball marks, and nothing after the ball was dead."""
    events = events or []
    d = dead_event(events)
    return [e for e in events if e["action"] != "dead" and (d is None or e["frame"] <= d["frame"])]


def _blank():
    return {"kills": 0, "attack_errors": 0, "attempts": 0, "hitting_pct": None,
            "aces": 0, "service_errors": 0, "serves": 0,
            "receptions": 0, "reception_errors": 0, "reception_avg": None, "_rsum": 0,
            "digs": 0, "block_solos": 0, "block_assists": 0, "total_blocks": 0.0,
            "set_assists": 0, "points": 0.0}


def _finish(s: dict) -> dict:
    s["hitting_pct"] = round((s["kills"] - s["attack_errors"]) / s["attempts"], 3) if s["attempts"] else None
    s["reception_avg"] = round(s["_rsum"] / s["receptions"], 2) if s["receptions"] else None
    s["points"] = s["kills"] + s["aces"] + s["block_solos"] + 0.5 * s["block_assists"]
    s["total_blocks"] = s["block_solos"] + 0.5 * s["block_assists"]
    s.pop("_rsum", None)
    return s


def rally_outcome_actions(rally: dict) -> None:
    """Mark the terminal event of a rally with result win/lose for its team."""
    ev = live(rally.get("events"))
    w = rally.get("winner")
    for e in ev:
        e.pop("_result", None)
    if not ev or w is None:
        return
    last = ev[-1]
    last["_result"] = "win" if last.get("team") == w else "lose"
    # an attack that got blocked for a point: the attacker made the error
    if last["action"] == "block" and len(ev) >= 2 and last["_result"] == "win" and ev[-2]["action"] == "attack":
        ev[-2]["_result"] = "lose"


def compute(rallies: list[dict], players: Optional[dict] = None,
            filt: Optional[dict] = None) -> dict:
    """Stats per team and per player track; `filt` may restrict set_number or rotation."""
    filt = filt or {}
    teams = {"A": _blank(), "B": _blank()}
    per_player: dict[int, dict] = defaultdict(_blank)
    player_team: dict[int, str] = {}
    by_rot = {t: {r: {"served": 0, "won_serving": 0, "received": 0, "won_receiving": 0} for r in range(1, 7)}
              for t in "AB"}
    team_rally = {t: {"served": 0, "won_serving": 0, "received": 0, "won_receiving": 0} for t in "AB"}

    for r in rallies:
        if filt.get("set") and r.get("set_number") != filt["set"]:
            continue
        if not r.get("scored", True):
            continue
        rally_outcome_actions(r)
        ev = live(r.get("events"))
        srv, w = r.get("serving_team"), r.get("winner")
        if srv in ("A", "B") and w in ("A", "B"):
            rec = "B" if srv == "A" else "A"
            team_rally[srv]["served"] += 1
            team_rally[rec]["received"] += 1
            team_rally[srv]["won_serving"] += w == srv
            team_rally[rec]["won_receiving"] += w == rec
            rots = r.get("rotations") or {}
            for t, key_s, key_w in ((srv, "served", "won_serving"), (rec, "received", "won_receiving")):
                ro = rots.get(t)
                if ro in range(1, 7):
                    by_rot[t][ro][key_s] += 1
                    by_rot[t][ro][key_w] += w == t
        for i, e in enumerate(ev):
            t, pid, a = e.get("team"), e.get("player_track"), e.get("action")
            if t not in ("A", "B"):
                continue
            targets = [teams[t]]
            if pid is not None:
                targets.append(per_player[pid])
                player_team[pid] = t
            res = e.get("_result")
            for s in targets:
                if a == "attack":
                    s["attempts"] += 1
                    s["kills"] += res == "win"
                    s["attack_errors"] += res == "lose"
                elif a == "serve":
                    s["serves"] += 1
                    s["aces"] += res == "win"
                    s["service_errors"] += res == "lose"
                elif a == "reception":
                    s["receptions"] += 1
                    rt = e.get("rating")
                    if rt is not None:
                        s["_rsum"] += rt
                    s["reception_errors"] += rt == 0
                elif a == "dig":
                    s["digs"] += 1
                elif a == "block" and res == "win":
                    n_blockers = e.get("n_blockers") or 1     # None on blocks marked by hand
                    if n_blockers >= 2:
                        s["block_assists"] += 1
                    else:
                        s["block_solos"] += 1
                elif a == "set":
                    nxt = ev[i + 1] if i + 1 < len(ev) else None
                    if nxt and nxt.get("action") == "attack" and nxt.get("_result") == "win" and nxt.get("team") == t:
                        s["set_assists"] += 1
        for e in ev:
            e.pop("_result", None)

    out_teams = {}
    for t in "AB":
        s = _finish(teams[t])
        tr = team_rally[t]
        s["rallies_served"], s["rallies_received"] = tr["served"], tr["received"]
        s["sideout_pct"] = round(tr["won_receiving"] / tr["received"], 3) if tr["received"] else None
        s["point_scoring_pct"] = round(tr["won_serving"] / tr["served"], 3) if tr["served"] else None
        s["by_rotation"] = {
            str(ro): {**v,
                      "sideout_pct": round(v["won_receiving"] / v["received"], 3) if v["received"] else None,
                      "point_scoring_pct": round(v["won_serving"] / v["served"], 3) if v["served"] else None}
            for ro, v in by_rot[t].items()}
        out_teams[t] = s
    out_players = {str(pid): {**_finish(s), "team": player_team.get(pid),
                              "label": (players or {}).get(pid)}
                   for pid, s in per_player.items()}
    return {"teams": out_teams, "players": out_players,
            "note": "computed from AI events; low-confidence events included (flagged in the rally panel)"}


def heatmaps(rallies: list[dict]) -> dict:
    """Point lists in court metres for the frontend to bin/filter.
    Each point: {x, y, team, player, set, rotation, rally, conf}."""
    out = {"serve_landing": [], "attack_landing": [], "positions": [], "digs": []}
    for r in rallies:
        ev = live(r.get("events"))
        for i, e in enumerate(ev):
            base = {"team": e.get("team"), "player": e.get("player_track"), "set": r.get("set_number"),
                    "rally": r.get("id"), "conf": e.get("confidence"),
                    "rotation": (r.get("rotations") or {}).get(e.get("team"))}
            if e.get("court_xy"):
                out["positions"].append({**base, "x": e["court_xy"][0], "y": e["court_xy"][1], "action": e["action"]})
            if e["action"] == "dig" and e.get("court_xy"):
                out["digs"].append({**base, "x": e["court_xy"][0], "y": e["court_xy"][1]})
            if e["action"] in ("serve", "attack"):
                land = e.get("landing_xy")
                if land is None:
                    nxt = ev[i + 1] if i + 1 < len(ev) else None
                    if nxt and nxt.get("team") != e.get("team") and nxt.get("court_xy"):
                        land = nxt["court_xy"]          # where the opponent played it
                    elif nxt is None and r.get("end_court_xy"):
                        land = r["end_court_xy"]
                if land:
                    key = "serve_landing" if e["action"] == "serve" else "attack_landing"
                    out[key].append({**base, "x": land[0], "y": land[1],
                                     "result": "win" if r.get("winner") == e.get("team") and nxt_is_last(ev, i) else None})
    return out


def nxt_is_last(ev, i) -> bool:
    return i == len(ev) - 1


def add_rotations(rallies: list[dict], start: Optional[dict] = None) -> None:
    """Per-rally rotation (1-6) for both teams from serve order. Rotation 1 =
    the rotation each team started the set in (true rotation numbers need the
    lineup, which vision can't know)."""
    cur_set, rot, prev_srv = None, None, None
    for r in rallies:
        if r.get("set_number") != cur_set:
            cur_set = r.get("set_number")
            rot = dict(start or {"A": 1, "B": 1})
            prev_srv = None
        srv = r.get("serving_team")
        if prev_srv is not None and srv is not None and srv != prev_srv:
            rot[srv] = rot[srv] % 6 + 1               # side-out: the new serving team rotates
        r["rotations"] = dict(rot)
        r["rotation"] = rot.get(srv) if srv else None
        if srv is not None:
            prev_srv = srv

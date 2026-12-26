"""Stage 4: rally segmentation, scoreboard OCR, score tracking, clip export.

Rally window (per shot):
* start = a little before the serve. The serve is the first ball sighting
  after a player is standing behind an end line (that player is the server;
  their team is the *visual* serving team);
* end = last ball sighting + 0.6 s (ball dead), capped at the shot end.
Shots with no ball activity (huddles, timeouts) produce no rally.

Score: the overlay is OCR'd at the start and end of each shot, then made
rule-consistent with `score.reconcile`. Missing winners are inferred later
from how the rally ended (Phase 5). Scoreboard left/right teams are matched
to the vision colour clusters by voting:
"previous point winner (scoreboard) == visual serving team (colour)".
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from . import score as S
from .court import COURT_L

PRE_SERVE_S = 1.5
POST_END_S = 0.6


def _ocr_reader():
    import easyocr
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def read_scoreboard(reader, frame: np.ndarray, roi=(0, 0, 1.0, 0.04)):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), max(int(roi[3] * h), 20)
    crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    res = reader.readtext(crop, detail=1)
    res.sort(key=lambda r: r[0][0][0])
    text = " ".join(r[1] for r in res)
    conf = float(np.mean([r[2] for r in res])) if res else 0.0
    state, rot = S.parse_scoreboard(text)
    if state is None:
        state, text = read_score_digits(reader, frame)
    return state, rot, conf, text


def read_score_digits(reader, frame: np.ndarray, roi=(0.34, 0, 0.66, 0.045)):
    """Second try on overlays OCR garbles: only the middle (sets and points), only digits."""
    h, w = frame.shape[:2]
    crop = cv2.resize(frame[0:int(roi[3] * h), int(roi[0] * w):int(roi[2] * w)], None, fx=3, fy=3,
                      interpolation=cv2.INTER_CUBIC)
    text = " ".join(reader.readtext(crop, allowlist="0123456789()-_ ", detail=0))
    return S.parse_score_digits(text), "digits: " + text


def team_order(raw_ocr: list[dict], names: list[str]) -> bool | None:
    """Overlay team order vs `names`. True if the overlay lists the teams the other way round from `names` (A should be left)."""
    def says(text, name):
        return text[:3].upper() == name[:3].upper() if len(text) >= 3 else False
    votes = [0, 0]
    for x in raw_ocr:
        t = x.get("text_first", x["text"]).split()
        if len(t) >= 2:
            votes[0] += says(t[0], names[0]) or says(t[-1], names[1])
            votes[1] += says(t[0], names[1]) or says(t[-1], names[0])
    if max(votes) < 5 or votes[0] == votes[1]:
        return None
    return votes[1] > votes[0]


def find_rallies(shots, ball_frames: dict[int, list], tracks_by_frame, fps: float):
    """Rally windows inside shots using ball activity + server detection."""
    rallies = []
    obs = np.array(sorted(int(f) for f, v in ball_frames.items() if v[3]), dtype=int)
    for s in shots:
        if (s.end - s.start) / fps < 3.0:
            continue
        o = obs[(obs >= s.start) & (obs < s.end)]
        if len(o) < 8:
            continue
        # Server side: the far end line is always in view, so a player standing
        # behind it in the 2 s before the first ball sighting means the far
        # team serves; otherwise the near team does (the near-end server is
        # usually below the bottom of the frame).
        serve_frame = int(o[0])
        far_server = 0
        lo = max(s.start, serve_frame - int(2 * fps))
        for f in range(lo, min(serve_frame + 5, s.end), 3):
            if any(p[8] < -0.5 and p[1] for p in tracks_by_frame(f)):
                far_server += 1
        n_checked = max(1, len(range(lo, min(serve_frame + 5, s.end), 3)))
        server_side = "far" if far_server / n_checked >= 0.3 else "near"
        server_team = s.far_team if server_side == "far" else s.near_team
        start = max(s.start, serve_frame - int(PRE_SERVE_S * fps))
        end = min(s.end - 1, int(o[-1]) + int(POST_END_S * fps))
        if (end - start) / fps < 2.0:
            continue
        rallies.append({"shot": s.id, "start": int(start), "end": int(end), "serve_frame": serve_frame,
                        "visual_server_team": server_team, "server_side": server_side,
                        "last_ball_frame": int(o[-1])})
    return rallies


class TrackIndex:
    """Lazy per-frame access to tracks/chunk_*.json."""

    def __init__(self, d: Path, chunk: int = 300):
        self.d, self.chunk, self.cache = d, chunk, {}

    def __call__(self, f: int):
        c = f // self.chunk
        if c not in self.cache:
            p = self.d / f"chunk_{c:05d}.json"
            self.cache = {c: json.loads(p.read_text())["frames"] if p.exists() else {}}
        return self.cache[c].get(str(f), [])


def export_clip(video: str, start_s: float, end_s: float, out: Path) -> bool:
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-loglevel", "error", "-ss", f"{start_s:.3f}", "-i", video, "-t", f"{end_s - start_s:.3f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-c:a", "aac", "-b:a", "96k",
           "-movflags", "+faststart", str(out)]
    return subprocess.run(cmd).returncode == 0


def underlined_side(frame: np.ndarray, roi=(0.3, 0.02, 0.7, 0.056)) -> str | None:
    """The overlay underlines the serving team's score: "A" (left), "B" (right) or None."""
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame[int(roi[1] * h):int(roi[3] * h), int(roi[0] * w):int(roi[2] * w)], cv2.COLOR_BGR2GRAY)
    mid = 0.4985 * w - roi[0] * w                    # the dash between the two scores
    best = None
    for y, row in enumerate(g > 170):
        edges = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
        for x0, x1 in zip(edges[::2], edges[1::2]):
            # under one of the two scores: as wide as a digit or two, close to the dash
            near = 0.004 * w < abs((x0 + x1) / 2 - mid) < 0.045 * w
            if near and 0.009 * w <= x1 - x0 <= 0.02 * w and (best is None or y > best[0]):
                best = (y, (x0 + x1) / 2)
    if best is None:
        return None
    # a real underline has nothing but dark picture right below it
    below = g[best[0] + 3:best[0] + 6]
    if below.size and (below > 170).mean() > 0.02:
        return None
    # a digit's own bottom stroke isn't an underline: it has digit right above it
    above = g[max(best[0] - 4, 0):best[0] - 1, int(best[1] - 0.004 * w):int(best[1] + 0.004 * w)]
    if above.size and (above > 170).mean() > 0.3:
        return None
    return "A" if best[1] < mid else "B"


def serving_side(frame_at, r: dict, fps: float) -> str | None:
    """Underline at several moments before the serve (some overlays show it only a moment later)."""
    seen = [underlined_side(frame_at(f)) for f in sorted({r["start"] + 5, r["start"] + int(fps), r["start"] + int(2 * fps),
                                                       max(r["start"], (r.get("serve_frame") or r["start"]) - 5)}) if f < r["end"]]
    seen = [s for s in seen if s]
    return max(set(seen), key=seen.count) if seen else None


def score_rallies(match, windows: list[dict], raw_ocr: list[dict], serving_seen: list, ball_frames, tracks, log=print) -> dict:
    """Scores, servers and winners for the rally windows.

    The overlay shows the score going INTO a rally for as long as that rally is on screen,
    and changes at the cut to the next one. So every reading taken during rally i is the
    state before rally i, and who won it only shows in rally i + 1.
    """
    from .contacts import find_serve
    n = len(windows)
    readings = [S.Reading(x["rally"], tuple(x["state"]), x["conf"]) for x in raw_ocr if x["state"]]
    first = next((r.state for r in readings if r.index == 0), (0, 0, 0, 0))
    states = S.reconcile(readings, n, start=first)
    winners = S.winners_from_states(states)          # in scoreboard terms: A=left, B=right
    agree = [(w == serving_seen[i + 1]) for i, w in enumerate(winners[:-1]) if w in ("A", "B") and serving_seen[i + 1]]
    if len(agree) >= 10 and sum(agree) < 0.8 * len(agree):
        # the underline isn't being read right on this overlay: go by "the winner serves next"
        log(f"  serving underline unreliable here ({sum(agree)}/{len(agree)} agree with the scores): not used")
        serving_seen = [None] * n
    servers = [seen or sv for seen, sv in zip(serving_seen, S.servers(winners, None))]
    log(f"  score: {sum(s is not None for s in states[:n])}/{n} rallies read, "
        f"{sum(w in ('A', 'B') for w in winners)} winners, {sum(w == S.NO_POINT for w in winners)} without a point; "
        f"winner serves next in {sum(agree)}/{len(agree)}")

    # ---- which colour is which team: who really stands at the end line with the ball?
    shots = {s.id: s for s in match.shots}
    votes, seen_team = {"same": 0, "swap": 0}, []
    for i, r in enumerate(windows):
        sh = shots[r["shot"]]
        sv = find_serve(ball_frames, tracks, r["start"], r["end"], match.match.fps, None)
        t = None if sv is None else (sh.far_team if sv["player"][8] < 9 else sh.near_team)
        seen_team.append(t)
        if t and servers[i]:
            votes["same" if t == servers[i] else "swap"] += 1
    total, margin = votes["same"] + votes["swap"], abs(votes["same"] - votes["swap"])
    decisive = total >= 6 and margin >= max(3, 0.25 * total)
    swap = decisive and votes["swap"] > votes["same"]
    log(f"  team colours: {votes} → {'swap' if swap else 'match the scoreboard' if decisive else 'unsure, left as is'}")

    out = []
    for i, r in enumerate(windows):
        b, a, w = states[i], states[i + 1], winners[i]
        vis = {"A": "B", "B": "A"}.get(seen_team[i]) if swap else seen_team[i]
        out.append({
            "serving_team": servers[i] or vis,
            "set_number": (b[0] + b[1] + 1) if b else None,
            "score_before": [b[2], b[3]] if b else None, "sets_before": [b[0], b[1]] if b else None,
            "score_after": [a[2], a[3]] if a else None, "sets_after": [a[0], a[1]] if a else None,
            "winner": w if w != S.NO_POINT else None,
            "winner_source": "ocr" if w not in (None, S.NO_POINT) else None,
            "scored": w != S.NO_POINT,
        })
    return {"rallies": out, "swap": swap, "summary": {
        "ocr_states": sum(s is not None for s in states), "ocr_winners": sum(w in ("A", "B") for w in winners),
        "unscored_windows": sum(w == S.NO_POINT for w in winners), "winner_serves_next": [sum(agree), len(agree)],
        "team_swap": swap, "votes": votes, "team_mapping_confident": bool(decisive)}}


def rescore(match, out_dir: Path, reread: bool = False, log=print) -> dict:
    """Redo scores, servers and winners from the saved scoreboard readings. With `reread`,
    readings that couldn't be parsed are read again (digits only). Hand-set winners stay."""
    ball = json.loads((out_dir / "ball.json").read_text())["frames"]
    raw = json.loads((out_dir / "ocr_debug.json").read_text())
    cap = cv2.VideoCapture(match.match.video_path)
    if reread:
        reader, n = _ocr_reader(), 0
        for x in raw:
            x["state"] = list(st) if (st := S.parse_scoreboard(x["text"])[0]) else None
            if x["state"] is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, x["frame"])
                ok, im = cap.read()
                st, text = read_score_digits(reader, im) if ok else (None, "")
                x["state"], n = list(st) if st else None, n + 1
                x.setdefault("text_first", x["text"])
                x["text"] = text
        (out_dir / "ocr_debug.json").write_text(json.dumps(raw, indent=0))
        log(f"  re-read {n} scoreboard readings")
    def frame_at(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        return cap.read()[1]
    seen = [serving_side(frame_at, {"start": r.start_frame, "end": r.end_frame, "serve_frame": r.serve_frame},
                         match.match.fps) for r in match.rallies]
    res = score_rallies(match, [{"shot": r.shot, "start": r.start_frame, "end": r.end_frame} for r in match.rallies],
                        raw, seen, ball, TrackIndex(out_dir / "tracks"), log)
    out = []
    res["names_swapped"] = team_order(raw, [t.name for t in match.match.teams])
    for r, x in zip(match.rallies, res["rallies"]):
        if r.winner_source == "manual":
            x = {**x, "winner": r.winner, "winner_source": "manual", "scored": True}
        out.append({**r.model_dump(), **x})
    return {**res, "rallies": out}


def run(match, out_dir: Path, clips: bool = True, log=print) -> dict:
    t0 = time.time()
    fps = match.match.fps
    ball = json.loads((out_dir / "ball.json").read_text())
    tracks = TrackIndex(out_dir / "tracks")
    rallies = find_rallies(match.shots, ball["frames"], tracks, fps)
    log(f"  {len(rallies)} rally windows from {len(match.shots)} shots")

    # ---- OCR twice per rally, near its start and end (both show the score going into it)
    reader = _ocr_reader()
    cap = cv2.VideoCapture(match.match.video_path)

    def frame_at(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        return cap.read()[1]

    raw_ocr, rot_reads, seen = [], {}, []
    ends = {s.id: s.end for s in match.shots}
    for i, r in enumerate(rallies):
        for when, f in (("start", r["start"] + 5), ("end", min(r["end"] + int(1.5 * fps), ends[r["shot"]] - 2))):
            im = frame_at(f)
            st, rot, conf, text = read_scoreboard(reader, im)
            raw_ocr.append({"rally": i, "when": when, "frame": f, "text": text, "conf": round(conf, 2),
                            "state": list(st) if st else None})
            if when == "start":
                seen.append(serving_side(frame_at, r, fps))
                if rot:
                    rot_reads[i] = rot
    res = score_rallies(match, rallies, raw_ocr, seen, ball["frames"], tracks, log)
    swap = res["swap"]
    out = [{"id": i, "shot": r["shot"], "start_frame": r["start"], "end_frame": r["end"],
            "serve_frame": r["serve_frame"], "last_ball_frame": r["last_ball_frame"], "server_side": r["server_side"],
            "rotation_overlay": list(rot_reads[i]) if i in rot_reads else None, **x}
           for i, (r, x) in enumerate(zip(rallies, res["rallies"]))]

    # ---- clips
    if clips:
        cdir = out_dir / "clips"
        cdir.mkdir(exist_ok=True)
        for r in out:
            p = cdir / f"rally_{r['id']:03d}.mp4"
            if not p.exists():
                export_clip(match.match.video_path, r["start_frame"] / fps, (r["end_frame"] + 1) / fps, p)
            r["clip_path"] = f"clips/{p.name}"
    (out_dir / "ocr_debug.json").write_text(json.dumps(raw_ocr, indent=0))
    durs = [(r["end_frame"] - r["start_frame"]) / fps for r in out]
    summary = {"rallies": len(out), **res["summary"],
               "median_rally_s": round(float(np.median(durs)), 1) if durs else 0,
               "runtime_s": round(time.time() - t0, 1)}
    log(f"  rallies: {summary}")
    return {"rallies": out, "summary": summary, "swap": swap}

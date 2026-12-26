"""SIDEOUT command line.

    sideout process VIDEO [--title ...] [--team-a USA --team-b BUL] [--every 2]
    sideout calibrate MATCH_ID --view 0 --points '{"far_left":[x,y], ...}'
    sideout serve [--port 8000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import stage_court, store
from .schema import MatchFile, MatchInfo, TeamInfo
from .video import Video, match_id_for


def cmd_process(a) -> int:
    path = Path(a.video).resolve()
    mid = a.id or match_id_for(path)
    out = store.match_dir(mid)
    print(f"[sideout] match {mid} → {out}")
    with Video(path) as v:
        info = v.info
        print(f"  {info.width}x{info.height} @ {info.fps:.2f} fps, {info.duration_s / 60:.1f} min")
        m = MatchFile(match=MatchInfo(
            id=mid, title=a.title or path.stem, event=a.event or "", date=a.date,
            teams=[TeamInfo(id="A", name=a.team_a), TeamInfo(id="B", name=a.team_b)],
            video_path=str(path), fps=info.fps, frame_count=info.frame_count,
            width=info.width, height=info.height))
        print("[stage 1] court mapping")
        t = time.time()
        r = stage_court.run(v, out, every_s=a.every)
    m.views, m.view_segments = r["views"], r["view_segments"]
    r["stats"]["sec_per_video_min"] = round((time.time() - t) / (info.duration_s / 60), 2)
    m.processing["court"] = r["stats"]
    store.save(m)
    print(f"  done: {r['stats']}")
    for vw in m.views:
        if vw.needs_review:
            print(f"  ! view {vw.id} needs manual calibration (open it in the UI)")
    return 0


def _main_homography(m):
    from .court import Homography
    v = next((v for v in m.views if v.homography is not None), None)
    if v is None:
        raise SystemExit("no calibrated view: run `sideout process` / calibrate first")
    return Homography.from_dict(v.homography.model_dump())


def cmd_players(a) -> int:
    from . import stage_players
    m = store.load(a.match_id)
    h = _main_homography(m)
    out = store.match_dir(a.match_id)
    t = time.time()
    raw = out / "players_raw.npz"
    if not a.post_only:
        print("[stage 2] players: detect + pose + track")
        raw = stage_players.detect(m.match.video_path, h, out, model_name=a.model,
                                   start=a.start, end=a.end)
    det_s = time.time() - t
    print("[stage 2] players: postprocess")
    r = stage_players.postprocess(raw, h, m.match.fps, m.match.frame_count, m.match.height, out)
    from .schema import Shot
    m.shots = [Shot(**s) for s in r["shots"]]
    m.files["tracks_dir"] = "tracks"
    m.files["tracks_index"] = "tracks.json"
    for t_ in m.match.teams:
        t_.color = r["summary"]["team_colors"][t_.id]
    st = dict(r["summary"])
    if not a.post_only:
        n = (a.end or m.match.frame_count) - a.start
        st["detect_runtime_s"] = round(det_s, 1)
        st["sec_per_video_min"] = round(det_s / (n / m.match.fps / 60), 1)
        st["model"] = a.model
    m.processing["players"] = {**m.processing.get("players", {}), **st}
    store.save(m)
    return 0


def cmd_teams(a) -> int:
    """Swap which colour cluster is team A vs B (vision can't read team names)."""
    m = store.load(a.match_id)
    swap_teams(m)
    print("swapped team A/B")
    return 0


def swap_teams(m) -> None:
    import json as _j
    d = store.match_dir(m.match.id)
    swap = {"A": "B", "B": "A"}
    for s in m.shots:
        s.far_team, s.near_team = swap.get(s.far_team), swap.get(s.near_team)
    ca, cb = m.match.teams[0].color, m.match.teams[1].color
    m.match.teams[0].color, m.match.teams[1].color = cb, ca
    idx = _j.loads((d / "tracks.json").read_text())
    for t in idx["tracks"]:
        t["team"] = swap.get(t["team"])
    idx["shots"] = [s.model_dump() for s in m.shots]
    (d / "tracks.json").write_text(_j.dumps(idx, separators=(",", ":")))
    for p in (d / "tracks").glob("chunk_*.json"):
        c = _j.loads(p.read_text())
        for ps in c["frames"].values():
            for row in ps:
                row[1] = swap.get(row[1])
        p.write_text(_j.dumps(c, separators=(",", ":")))
    store.save(m)


def cmd_ball_candidates(a) -> int:
    from .ball_candidates import detect_candidates
    m = store.load(a.match_id)
    detect_candidates(m.match.video_path, store.match_dir(a.match_id), model_name=a.model,
                      start=a.start, end=a.end, ball_class=a.ball_class)
    return 0


def cmd_ball(a) -> int:
    from . import stage_ball
    m = store.load(a.match_id)
    print("[stage 3] ball tracking")
    st = stage_ball.run(m, store.match_dir(a.match_id), _main_homography(m), retrain=not a.no_retrain)
    m.files["ball"] = "ball.json"
    m.processing["ball"] = st
    store.save(m)
    return 0


def cmd_rallies(a) -> int:
    from . import stage_rallies
    from .schema import Rally
    m = store.load(a.match_id)
    print("[stage 4] rallies + score")
    r = stage_rallies.run(m, store.match_dir(a.match_id), clips=not a.no_clips)
    if r["swap"]:
        swap_teams(m)
        m = store.load(a.match_id)
        print("  swapped colour clusters so team A = scoreboard-left team")
    old = {x.id: x for x in m.rallies}
    m.rallies = [Rally(**{**(old[x["id"]].model_dump() if x["id"] in old else {}), **x}) for x in r["rallies"]]
    m.processing["rallies"] = r["summary"]
    store.save(m)
    return 0


def cmd_retrack(a) -> int:
    from . import stage_ball
    m = store.load(a.match_id)
    m.processing["ball"] = stage_ball.retrack(m, store.match_dir(a.match_id), _main_homography(m))
    store.save(m)
    return 0


def cmd_rescore(a) -> int:
    from . import stage_rallies
    from .schema import Rally
    m = store.load(a.match_id)
    r = stage_rallies.rescore(m, store.match_dir(a.match_id), reread=a.reread)
    if r.get("names_swapped"):
        m.match.teams[0].name, m.match.teams[1].name = m.match.teams[1].name, m.match.teams[0].name
        print(f"  the scoreboard lists {m.match.teams[0].name} first: team names swapped to match it")
    m.rallies = [Rally(**x) for x in r["rallies"]]
    m.processing["rallies"] = {**(m.processing.get("rallies") or {}), **r["summary"]}
    store.save(m)
    if r["swap"]:
        swap_teams(m)
        print("  swapped colour clusters so team A = scoreboard-left team")
    return 0


def cmd_events(a) -> int:
    from . import stage_events
    from .schema import Rally
    m = store.load(a.match_id)
    print("[stage 5] contacts + actions")
    r = stage_events.run(m, store.match_dir(a.match_id))
    m.rallies = [Rally(**x) for x in r["rallies"]]
    m.processing["events"] = r["summary"]
    from .stage_stats import recompute
    recompute(m)
    store.save(m)
    return 0


def cmd_train_actions(a) -> int:
    from .action_model import retrain_all
    r = retrain_all(store)
    print(f"taught touches: {r['labels']}  {r['by_action']}")
    print(f"rules accuracy on them: {r.get('rules_accuracy')}   learned model (held-out rallies): {r.get('model_accuracy')}")
    if r.get("mistakes"):
        print(f"model's most common mistakes: {r['mistakes']}")
    print(("USING learned model: " if r["active"] else "keeping rules: ") + r["reason"])
    print(f"relabelled touches: {r['relabelled']}")
    return 0


def cmd_worker(a) -> int:
    from . import jobs
    jobs._loop(until_empty=True)
    for j in jobs.all_jobs():
        print(j["id"], j["state"], j["error"] or "")
    return 0


def cmd_stats(a) -> int:
    from .stage_stats import recompute
    m = store.load(a.match_id)
    recompute(m)
    store.save(m)
    t = m.stats["match"]["teams"]
    for k in "AB":
        print(k, {x: t[k][x] for x in ("kills", "attempts", "hitting_pct", "aces", "service_errors",
                                        "reception_avg", "digs", "total_blocks", "sideout_pct")})
    return 0


def cmd_summarize(a) -> int:
    from . import summaries
    m = store.load(a.match_id)
    print("[stage 7] summaries + scouting report")
    summaries.run(m, use_llm=a.llm)
    store.save(m)
    return 0


def cmd_eval(a) -> int:
    import json as _j
    from . import evaluate
    m = store.load(a.match_id)
    out = evaluate.run(m, store.match_dir(a.match_id))
    store.save(m)
    print(_j.dumps(out, indent=1))
    return 0


def cmd_calibrate(a) -> int:
    pts = json.loads(a.points)
    m = store.apply_manual_calibration(a.match_id, a.view, pts)
    v = next(v for v in m.views if v.id == a.view)
    print(f"view {a.view}: manual homography, reprojection error "
          f"{v.homography.reprojection_error_px:.2f}px")
    return 0


def cmd_serve(a) -> int:
    import uvicorn
    uvicorn.run("sideout.api:app", host=a.host, port=a.port, reload=False)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="sideout")
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("process", help="process a match video")
    pp.add_argument("video")
    pp.add_argument("--id")
    pp.add_argument("--title")
    pp.add_argument("--event")
    pp.add_argument("--date")
    pp.add_argument("--team-a", default="Team A")
    pp.add_argument("--team-b", default="Team B")
    pp.add_argument("--every", type=float, default=2.0, help="sampling interval (s) for view detection")
    pp.set_defaults(fn=cmd_process)
    pc = sub.add_parser("calibrate", help="manual 4+ point court calibration")
    pc.add_argument("match_id")
    pc.add_argument("--view", type=int, default=0)
    pc.add_argument("--points", required=True, help="JSON {keypoint_name: [x, y]}")
    pc.set_defaults(fn=cmd_calibrate)
    pl = sub.add_parser("players", help="stage 2: player detection/pose/tracking/teams")
    pl.add_argument("match_id")
    pl.add_argument("--model", default="yolo11s-pose.pt")
    pl.add_argument("--start", type=int, default=0)
    pl.add_argument("--end", type=int)
    pl.add_argument("--post-only", action="store_true", help="re-run postprocessing only")
    pl.set_defaults(fn=cmd_players)
    pt = sub.add_parser("teams", help="swap team A/B assignment")
    pt.add_argument("match_id")
    pt.add_argument("--swap", action="store_true", required=True)
    pt.set_defaults(fn=cmd_teams)
    bcand = sub.add_parser("ball-candidates", help="stage 3a: detector pass for ball candidates (GPU)")
    bcand.add_argument("match_id")
    bcand.add_argument("--model", default="yolo11s.pt")
    bcand.add_argument("--start", type=int, default=0)
    bcand.add_argument("--end", type=int)
    bcand.add_argument("--ball-class", type=int, default=32, help="32 = COCO sports ball; 0 for a fine-tuned 1-class model")
    bcand.set_defaults(fn=cmd_ball_candidates)
    pb = sub.add_parser("ball", help="stage 3: ball tracking (needs candidates + players)")
    pb.add_argument("match_id")
    pb.add_argument("--no-retrain", action="store_true")
    pb.set_defaults(fn=cmd_ball)
    pr = sub.add_parser("rallies", help="stage 4: rally segmentation, score OCR, clips")
    pr.add_argument("match_id")
    pr.add_argument("--no-clips", action="store_true")
    pr.set_defaults(fn=cmd_rallies)
    for name, fn, h in (("retrack", cmd_retrack, "track the ball again from saved scores (no video pass)"),
                        ("rescore", cmd_rescore, "redo scores and winners from saved scoreboard readings")):
        px = sub.add_parser(name, help=h)
        px.add_argument("match_id")
        if name == "rescore":
            px.add_argument("--reread", action="store_true", help="read unparsed scoreboards again, digits only")
        px.set_defaults(fn=fn)
    pw = sub.add_parser("worker", help="analyze queued uploads outside the web server, then exit")
    pw.set_defaults(fn=cmd_worker)
    pt2 = sub.add_parser("train-actions", help="learn serve/pass/set/hit from your corrections, relabel all matches")
    pt2.set_defaults(fn=cmd_train_actions)
    pe = sub.add_parser("events", help="stage 5: contacts + action classification")
    pe.add_argument("match_id")
    pe.set_defaults(fn=cmd_events)
    pst = sub.add_parser("stats", help="stage 6: recompute stats + heatmaps")
    pst.add_argument("match_id")
    pst.set_defaults(fn=cmd_stats)
    psu = sub.add_parser("summarize", help="stage 7: rally summaries + scouting report")
    psu.add_argument("match_id")
    psu.add_argument("--llm", action="store_true", help="use Claude (billed; needs ant auth login or ANTHROPIC_API_KEY)")
    psu.set_defaults(fn=cmd_summarize)
    pev = sub.add_parser("eval", help="phase 9: score AI output against labels.json")
    pev.add_argument("match_id")
    pev.set_defaults(fn=cmd_eval)
    ps = sub.add_parser("serve", help="run the API server")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)
    ps.set_defaults(fn=cmd_serve)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

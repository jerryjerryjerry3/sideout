"""SIDEOUT HTTP API (FastAPI).

Run:  sideout serve   (or: uvicorn sideout.api:app --reload)
The Vite dev server proxies /api to this.
"""
from __future__ import annotations

from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from . import store
from .video import Video

app = FastAPI(title="SIDEOUT API", version="0.1.0")
_videos: dict[str, Video] = {}


def _match_or_404(match_id: str):
    try:
        return store.load(match_id)
    except FileNotFoundError:
        raise HTTPException(404, f"no match {match_id}")


def _video(match_id: str) -> Video:
    if match_id not in _videos:
        _videos[match_id] = Video(_match_or_404(match_id).match.video_path)
    return _videos[match_id]


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/matches")
def list_matches():
    out = []
    from . import jobs
    for mid in store.list_ids():
        j = jobs.read(mid)
        if j and j["state"] != "done":
            continue            # still processing: shown from /api/uploads instead
        m = store.load(mid)
        out.append({"id": mid, "title": m.match.title, "event": m.match.event,
                    "teams": [t.model_dump() for t in m.match.teams],
                    "duration_s": m.match.frame_count / m.match.fps,
                    "rallies": len(m.rallies), "reviewed": sum(r.reviewed for r in m.rallies), "source_kind": m.match.source_kind,
                    "views": len(m.views),
                    "needs_review": any(v.needs_review for v in m.views)})
    return out


@app.get("/api/matches/{match_id}")
def get_match(match_id: str):
    return _match_or_404(match_id).model_dump()


@app.get("/api/matches/{match_id}/files/{name:path}")
def get_file(match_id: str, name: str):
    p = (store.match_dir(match_id) / name).resolve()
    if store.match_dir(match_id).resolve() not in p.parents or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/matches/{match_id}/frame/{index}.jpg")
def get_frame(match_id: str, index: int):
    img = _video(match_id).frame(index)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(buf.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/matches/{match_id}/video")
def get_video(match_id: str):
    # FileResponse supports HTTP Range requests, so <video> can seek.
    return FileResponse(Path(_match_or_404(match_id).match.video_path), media_type="video/mp4")


class Calibration(BaseModel):
    image_points: dict[str, list[float]]


@app.post("/api/matches/{match_id}/views/{view_id}/calibration")
def post_calibration(match_id: str, view_id: int, body: Calibration):
    _match_or_404(match_id)
    try:
        m = store.apply_manual_calibration(match_id, view_id, body.image_points)
    except (ValueError, StopIteration) as e:
        raise HTTPException(400, str(e))
    return next(v for v in m.views if v.id == view_id).model_dump()


class EventEdit(BaseModel):
    action: str | None = None
    subtype: str | None = None
    team: str | None = None
    player_track: int | None = None
    rating: int | None = None
    frame: int | None = None
    xy: list[float] | None = None      # where you clicked, video pixels
    delete: bool = False


class RallyEdit(BaseModel):
    winner: str | None = None
    serving_team: str | None = None


def _save_and_recompute(m, r=None):
    """`r`: the rally that was edited; its ending and summary are refreshed too."""
    from .stage_stats import recompute
    if r is not None:
        from .stage_events import end_of_rally
        from .summaries import template_rally
        d = r.model_dump()
        r.end_reason = end_of_rally(d["events"], d)[1]
        if (m.processing.get("summaries") or {}).get("source", "template") == "template":
            r.summary = template_rally(r.model_dump(), {t.id: t.name for t in m.match.teams})
    recompute(m)
    store.save(m)
    return {"rally_count": len(m.rallies), "stats": m.stats, "heatmaps": m.heatmaps}


def _rally_or_404(m, rally_id: int):
    r = next((x for x in m.rallies if x.id == rally_id), None)
    if r is None:
        raise HTTPException(404, "no such rally")
    return r


def _teach(m, r, notes: list[tuple[int, dict | None]]):
    """Record corrections and re-analyze the rally with them. All or nothing."""
    from . import action_model as am
    from .stage_events import rebuild_rally
    d = store.match_dir(m.match.id)
    before = am.load_corrections(d)
    try:
        for frame, kw in notes:
            if kw is None:
                am.forget(d, frame, "dead")
            else:
                am.record(d, frame, **kw)
        r = rebuild_rally(m, r, d)
        out = _save_and_recompute(m, r)
    except Exception:
        am.save_corrections(d, before)
        raise
    out["rally"] = r.model_dump()
    return out


def _as_taught(e) -> tuple[int, dict]:
    return e.frame, dict(action=e.action, team=e.team, subtype=e.subtype, added=e.added or None)


@app.patch("/api/matches/{match_id}/rallies/{rally_id}/events/{idx}")
def edit_event(match_id: str, rally_id: int, idx: int, body: EventEdit):
    """Correct, confirm or delete a touch. Saved as training data, then the rally is re-read."""
    m = _match_or_404(match_id)
    r = _rally_or_404(m, rally_id)
    if not (0 <= idx < len(r.events)) or (body.frame is not None and r.events[idx].frame != body.frame):
        raise HTTPException(409, "that touch has changed: reload the page")
    e = r.events[idx]
    if body.delete:
        return _teach(m, r, [(e.frame, dict(deleted=True, added=e.added or None))])
    for k, v in body.model_dump(exclude_none=True, include={"action", "team", "subtype"}).items():
        setattr(e, k, v)
    return _teach(m, r, [_as_taught(e)])


@app.post("/api/matches/{match_id}/rallies/{rally_id}/events")
def add_event(match_id: str, rally_id: int, body: EventEdit):
    """Add a touch the AI missed. `xy` (video pixels) picks the player; without it the
    player nearest the tracked ball is used. action "dead" marks where the rally ended."""
    from .action_model import ACTIONS
    m = _match_or_404(match_id)
    r = _rally_or_404(m, rally_id)
    if body.frame is None or body.action not in ACTIONS:
        raise HTTPException(400, "need a frame and an action")
    nxt = min((x.start_frame for x in m.rallies if x.start_frame > r.start_frame), default=m.match.frame_count)
    if not (r.start_frame <= body.frame < nxt):
        raise HTTPException(400, "that moment isn't part of this rally")
    if any(e.frame == body.frame and (e.action == "dead") == (body.action == "dead") for e in r.events):
        raise HTTPException(400, "there's already one at this exact frame: change it in the list instead")
    notes = []
    if body.action == "dead":       # one taught dead ball per rally: the new one replaces it
        notes = [(e.frame, None) for e in r.events if e.action == "dead" and e.edited]
    notes.append((body.frame, dict(action=body.action, team=body.team, subtype=body.subtype, xy=body.xy,
                                   player_track=body.player_track, added=True)))
    return _teach(m, r, notes)


@app.post("/api/matches/{match_id}/rallies/{rally_id}/confirm")
def confirm_rally(match_id: str, rally_id: int, done: bool = True):
    """"This rally is right now": every touch still on the list is taught as it stands."""
    from .stats import live
    m = _match_or_404(match_id)
    r = _rally_or_404(m, rally_id)
    r.reviewed = done
    frames = {e["frame"] for e in live([x.model_dump() for x in r.events])}
    return _teach(m, r, [_as_taught(e) for e in r.events if e.frame in frames and not e.edited] if done else [])


@app.patch("/api/matches/{match_id}/rallies/{rally_id}")
def edit_rally(match_id: str, rally_id: int, body: RallyEdit):
    m = _match_or_404(match_id)
    r = next((x for x in m.rallies if x.id == rally_id), None)
    if r is None:
        raise HTTPException(404)
    if body.winner is not None:
        r.winner, r.winner_source = body.winner, "manual"
    if body.serving_team is not None:
        r.serving_team = body.serving_team
    out = _save_and_recompute(m, r)
    out["rally"] = r.model_dump()
    return out


@app.get("/api/actions/model")
def action_model_status():
    from . import action_model
    return action_model.status()


@app.post("/api/actions/train")
def action_model_train():
    """Retrain the action model on every match's taught touches, then relabel all matches."""
    from .action_model import retrain_all
    from .gitsync import save_training
    report = retrain_all(store)
    return {**report, "github": save_training(report)}


@app.get("/api/matches/{match_id}/clips/{rally_id}.mp4")
def get_clip(match_id: str, rally_id: int):
    p = store.match_dir(match_id) / "clips" / f"rally_{rally_id:03d}.mp4"
    if not p.is_file():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4", filename=f"{match_id}_rally_{rally_id:03d}.mp4")


@app.get("/api/matches/{match_id}/labels")
def get_labels(match_id: str):
    from .evaluate import load_labels
    _match_or_404(match_id)
    return load_labels(store.match_dir(match_id))


@app.put("/api/matches/{match_id}/labels")
def put_labels(match_id: str, body: dict):
    import json as _j
    _match_or_404(match_id)
    if not isinstance(body.get("ball", {}), dict) or not isinstance(body.get("contacts", []), list):
        raise HTTPException(400, "bad labels")
    p = store.match_dir(match_id) / "labels.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(_j.dumps({"ball": body.get("ball", {}), "contacts": body.get("contacts", [])}))
    tmp.replace(p)
    return {"ok": True}


@app.get("/api/matches/{match_id}/eval")
def get_eval(match_id: str):
    from . import evaluate
    m = _match_or_404(match_id)
    out = evaluate.run(m, store.match_dir(match_id))
    store.save(m)
    return out


# ---------------- uploads: add a match from the browser ----------------
VIDEO_ROOT = store.ROOT.parent / "videos"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}


@app.on_event("startup")
def _resume_jobs():
    from . import jobs
    jobs.start_worker()


@app.post("/api/uploads")
async def upload(request: Request, filename: str, title: str, team_a: str, team_b: str, event: str = ""):
    """Raw video bytes in the body (streamed to disk), match details in the query string.
    The match is queued and processed in the background; GET /api/uploads shows progress."""
    import re
    import secrets
    from . import jobs
    ext = Path(filename).suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"unsupported file type {ext or '?'}: use {', '.join(sorted(VIDEO_EXT))}")
    if not title.strip() or not team_a.strip() or not team_b.strip():
        raise HTTPException(400, "title and both team names are required")
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "match"
    mid = f"{slug}_{secrets.token_hex(3)}"
    dest = VIDEO_ROOT / mid / f"source{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(dest, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
            n += len(chunk)
    if n < 100_000:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "that file is empty or too small to be a match video")
    job = jobs.create(mid, dest, title.strip(), event.strip(), team_a.strip(), team_b.strip())
    return {**job, "bytes": n}


@app.get("/api/uploads")
def list_uploads():
    from . import jobs
    return [{**j, "progress": jobs.progress(j)} for j in jobs.all_jobs() if j["state"] != "done"]


@app.post("/api/uploads/{match_id}/retry")
def retry_upload(match_id: str):
    from . import jobs
    j = jobs.read(match_id)
    if not j or j["state"] != "failed":
        raise HTTPException(400, "only a failed upload can be retried")
    for st in j["stages"]:
        if st["state"] != "done":
            st["state"] = "pending"
    j["state"], j["error"] = "queued", None
    jobs.write(j)
    jobs.start_worker()
    jobs._wake.set()
    return j

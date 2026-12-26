"""Uploaded matches: a one-at-a-time background queue that runs the whole pipeline.

Each upload gets data/matches/<id>/job.json:
  {id, title, event, teams, video, state: queued|running|done|failed,
   stage, stages: [{name, state, seconds}], error, created}
Stages are separate `sideout` processes (so a crash in one doesn't take down
the API), run in order; player and ball detection run side by side. Finished
stages are skipped, so a job interrupted by a server restart resumes where it
stopped when the server comes back.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import store

SIDEOUT = [sys.executable, "-m", "sideout.cli"]
STAGES = [
    ("prepare", "Checking the video"),
    ("court", "Finding the court"),
    ("detect", "Tracking players and ball (longest step)"),
    ("ball", "Ball flight paths"),
    ("rallies", "Rallies + scoreboard"),
    ("events", "Touches + actions"),
    ("summaries", "Stats + summaries"),
]
_lock = threading.Lock()
_wake = threading.Event()
_worker: threading.Thread | None = None


def job_path(mid: str) -> Path:
    return store.match_dir(mid) / "job.json"


def read(mid: str) -> dict | None:
    p = job_path(mid)
    return json.loads(p.read_text()) if p.is_file() else None


def write(job: dict) -> None:
    p = job_path(job["id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, indent=1))
    tmp.replace(p)


def all_jobs() -> list[dict]:
    if not store.ROOT.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(store.ROOT.glob("*/job.json"))]


def create(mid: str, video: Path, title: str, event: str, team_a: str, team_b: str) -> dict:
    job = {"id": mid, "title": title, "event": event, "teams": [team_a, team_b], "video": str(video),
           "state": "queued", "stage": None, "error": None, "created": time.time(),
           "stages": [{"name": n, "label": l, "state": "pending", "seconds": None} for n, l in STAGES]}
    write(job)
    start_worker()
    _wake.set()
    return job


def start_worker() -> None:
    global _worker
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_loop, daemon=True, name="sideout-jobs")
            _worker.start()


class Interrupted(Exception):
    """A stage was stopped from outside (server shutdown), not a real failure."""


def _hold_lock():
    """Only one process may run jobs: `sideout worker` or the API, whichever is first.
    The other waits, and takes over if the holder goes away."""
    import fcntl
    store.ROOT.mkdir(parents=True, exist_ok=True)
    f = open(store.ROOT / ".worker.lock", "w")
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except BlockingIOError:
            time.sleep(15)


def _loop(until_empty: bool = False) -> None:
    lock = _hold_lock()  # noqa: F841 - held for the life of the process
    # a job left "running" by a server restart is resumed
    for j in all_jobs():
        if j["state"] == "running":
            j["state"] = "queued"
            write(j)
    while True:
        pending = sorted((j for j in all_jobs() if j["state"] == "queued"), key=lambda j: j["created"])
        if not pending:
            if until_empty:
                return
            _wake.wait(30)
            _wake.clear()
            continue
        _run(pending[0])


def _log(job) -> Path:
    return store.match_dir(job["id"]) / "pipeline.log"


def _sh(job, *args) -> subprocess.Popen:
    log = open(_log(job), "a")
    log.write(f"\n$ sideout {' '.join(args)}\n")
    log.flush()
    return subprocess.Popen([*SIDEOUT, *args], stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"},   # live progress in the log
                            cwd=str(Path(__file__).resolve().parents[2]))


def _ok(*procs) -> None:
    for p in procs:
        if p.wait() in (-15, -2, -9):
            raise Interrupted
        if p.returncode != 0:
            raise RuntimeError(f"`{' '.join(p.args[3:])}` failed (exit {p.returncode}); see pipeline.log")


def _run(job: dict) -> None:
    mid = job["id"]
    job["state"], job["error"] = "running", None
    write(job)
    try:
        for st in job["stages"]:
            if st["state"] == "done":
                continue
            st["state"], job["stage"] = "running", st["name"]
            write(job)
            t = time.time()
            _stage(job, st["name"])
            st["state"], st["seconds"] = "done", round(time.time() - t, 1)
            write(job)
        job["state"], job["stage"] = "done", None
    except Interrupted:
        for st in job["stages"]:
            if st["state"] == "running":
                st["state"] = "pending"
        job["state"] = "queued"
        write(job)
        time.sleep(5)            # usually this process is going down too
        return
    except Exception as e:  # noqa: BLE001 - shown to the user on the match card
        for st in job["stages"]:
            if st["state"] == "running":
                st["state"] = "failed"
        job["state"], job["error"] = "failed", str(e)
    write(job)


def _stage(job: dict, name: str) -> None:
    mid = job["id"]
    if name == "prepare":
        v = Path(job["video"])
        if not v.is_absolute():
            v = Path(__file__).resolve().parents[2] / v
        job["video"] = str(ensure_browser_playable(v, _log(job)))
    elif name == "court":
        a, b = job["teams"]
        _ok(_sh(job, "process", job["video"], "--id", mid, "--title", job["title"], "--event", job["event"],
                "--team-a", a, "--team-b", b))
    elif name == "detect":
        _ok(_sh(job, "players", mid), _sh(job, "ball-candidates", mid))
    elif name == "ball":
        _ok(_sh(job, "ball", mid))
    elif name == "rallies":
        _ok(_sh(job, "rallies", mid))
    elif name == "events":
        _ok(_sh(job, "events", mid))
    elif name == "summaries":
        _ok(_sh(job, "stats", mid))
        _ok(_sh(job, "summarize", mid))


def ensure_browser_playable(video: Path, log: Path) -> Path:
    """Browsers only reliably play H.264 MP4: re-encode anything else once."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    ok = cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0
    fourcc = (int(cap.get(cv2.CAP_PROP_FOURCC)) & 0xFFFFFFFF).to_bytes(4, "little").decode("latin1").lower()
    cap.release()
    if not ok:
        raise RuntimeError("couldn't read that video file")
    if video.suffix.lower() == ".mp4" and fourcc in ("avc1", "h264"):
        return video
    import imageio_ffmpeg
    out = video.with_name(video.stem + "_h264.mp4")
    with open(log, "a") as lf:
        lf.write(f"\nre-encoding {video.name} ({fourcc}) to H.264 MP4\n")
        lf.flush()
        r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(video), "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-movflags", "+faststart", str(out)],
                           stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError("re-encoding the video failed; see pipeline.log")
    video.unlink()
    return out


def progress(job: dict) -> float:
    """Rough 0-1 progress; detection is ~85% of the time."""
    w = {"prepare": 1, "court": 1, "detect": 85, "ball": 4, "rallies": 4, "events": 1, "summaries": 1}
    tot = sum(w.values())
    done = sum(w[s["name"]] for s in job["stages"] if s["state"] == "done")
    cur = next((s for s in job["stages"] if s["state"] == "running"), None)
    if cur and cur["name"] == "detect":
        done += w["detect"] * _detect_fraction(job["id"])
    return round(done / tot, 3)


def _detect_fraction(mid: str) -> float:
    """Read the frame counter both detection passes print to pipeline.log."""
    import re
    p = store.match_dir(mid) / "pipeline.log"
    if not p.is_file():
        return 0.0
    tail = p.read_bytes()[-20000:].decode("utf8", "replace")
    fr = [int(a) / int(b) for a, b in re.findall(r"(\d+)/(\d+)", tail) if int(b) > 1000]
    return min(fr[-1], 1.0) if fr else 0.0

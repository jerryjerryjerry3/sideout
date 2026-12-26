"""Save your training to GitHub: one commit per Retrain that really changed something.

Only the corrections and the trained model are committed, never other files you may be
editing. Off unless this clone turns it on:  git config sideout.autopush true
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PATHS = ["models/action_model.json", "data/matches/*/corrections.json"]


def _git(*args, repo: Path, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=timeout,
                          env={**__import__("os").environ, "GIT_TERMINAL_PROMPT": "0"})


def _message(report: dict, taught: int, before: int) -> str:
    title = f"Train: {taught} corrections" + (f" (+{taught - before})" if taught > before else "")
    if report.get("model_accuracy") is None:
        return title
    return (f"{title}, learned model {report['model_accuracy']:.0%} vs rules {report['rules_accuracy']:.0%}\n\n"
            f"Real touches: {report.get('real_touches')}. In use: {'learned model' if report.get('active') else 'rules'}.")


def save_training(report: dict, repo: Path = REPO) -> dict:
    """{state: off | unchanged | pushed | saved (not pushed yet) | failed, detail}"""
    try:
        if _git("config", "--bool", "sideout.autopush", repo=repo).stdout.strip() != "true":
            return {"state": "off"}
        files = [str(p.relative_to(repo)) for pat in PATHS for p in sorted(repo.glob(pat))]
        taught = sum(len(json.loads((repo / f).read_text())) for f in files if f.endswith("corrections.json"))
        before = 0
        for f in files:
            old = _git("show", f"HEAD:{f}", repo=repo)
            if f.endswith("corrections.json") and old.returncode == 0:
                before += len(json.loads(old.stdout))
        _git("add", "--", *files, repo=repo)
        if _git("diff", "--cached", "--quiet", "--", *files, repo=repo).returncode != 0:
            c = _git("commit", "-m", _message(report, taught, before), "--", *files, repo=repo)
            if c.returncode != 0:
                return {"state": "failed", "detail": (c.stderr or c.stdout).strip()[-200:]}
        elif not _git("log", "--oneline", "@{u}..HEAD", repo=repo).stdout.strip():
            return {"state": "unchanged"}
        p = _git("push", repo=repo)
        return {"state": "pushed"} if p.returncode == 0 else {"state": "saved", "detail": p.stderr.strip()[-200:]}
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        return {"state": "failed", "detail": str(e)[-200:]}     # training itself already succeeded

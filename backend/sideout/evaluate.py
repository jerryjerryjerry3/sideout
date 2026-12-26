"""Phase 9: score AI output against hand labels (labels.json from the Label page).

labels.json = {"ball": {frame: [x, y] | null}, "contacts": [{frame, action, team}]}

Ball (per labeled frame):
  recall@15px    = labeled-visible frames where the tracker has an *observed* ball within 15 px
  precision      = tracker-observed frames (among labeled ones) that are within 15 px of a visible label
  median_err_px  = over matched frames
Contacts (matched within ±CONTACT_TOL frames, greedy by distance):
  precision / recall / F1 for contact detection; action accuracy and team accuracy on matches;
  a confusion table of action labels.
Event edits made in the UI (`edited: true`) are also counted as labels for actions.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

BALL_TOL_PX = 15
CONTACT_TOL = 5


def load_labels(d: Path) -> dict:
    p = d / "labels.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"ball": {}, "contacts": []}


def eval_ball(labels: dict, ball: dict) -> dict:
    fr = ball.get("frames", {})
    lab = labels.get("ball", {})
    if not lab:
        return {"labeled_frames": 0}
    vis = {f: xy for f, xy in lab.items() if xy}
    tp = fp = fn = 0
    errs = []
    for f, xy in lab.items():
        b = fr.get(str(f))
        has = b is not None and b[3]
        if xy:
            if has:
                e = float(np.hypot(b[0] - xy[0], b[1] - xy[1]))
                if e <= BALL_TOL_PX:
                    tp += 1
                    errs.append(e)
                else:
                    fp += 1
                    fn += 1
            else:
                fn += 1
        elif has:
            fp += 1
    return {"labeled_frames": len(lab), "labeled_visible": len(vis),
            "recall": round(tp / max(len(vis), 1), 3), "precision": round(tp / max(tp + fp, 1), 3),
            "median_err_px": round(float(np.median(errs)), 1) if errs else None, "tol_px": BALL_TOL_PX}


def eval_contacts(labels: dict, rallies: list[dict]) -> dict:
    gt = labels.get("contacts", [])
    if not gt:
        return {"labeled_contacts": 0}
    lo, hi = min(c["frame"] for c in gt) - 30, max(c["frame"] for c in gt) + 30
    pred = [e for r in rallies for e in r.get("events", []) if lo <= e["frame"] <= hi and not e.get("edited")]
    used = set()
    matches = []
    for g in sorted(gt, key=lambda c: c["frame"]):
        best, bd = None, CONTACT_TOL + 1
        for i, p in enumerate(pred):
            d = abs(p["frame"] - g["frame"])
            if i not in used and d < bd:
                best, bd = i, d
        if best is not None:
            used.add(best)
            matches.append((g, pred[best]))
    tp = len(matches)
    prec, rec = tp / max(len(pred), 1), tp / max(len(gt), 1)
    conf = Counter(f"{g['action']}→{p['action']}" for g, p in matches)
    return {"labeled_contacts": len(gt), "predicted_in_range": len(pred), "matched": tp,
            "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
            "action_accuracy": round(sum(g["action"] == p["action"] for g, p in matches) / max(tp, 1), 3),
            "team_accuracy": round(sum(g.get("team") == p.get("team") for g, p in matches) / max(tp, 1), 3),
            "confusion": dict(conf.most_common()), "tol_frames": CONTACT_TOL}


def eval_edits(rallies: list[dict]) -> dict:
    ed = [e for r in rallies for e in r.get("events", []) if e.get("edited")]
    return {"edited_events": len(ed)}


def run(m, d: Path) -> dict:
    labels = load_labels(d)
    ball = json.loads((d / "ball.json").read_text()) if (d / "ball.json").exists() else {}
    rallies = [r.model_dump() for r in m.rallies]
    out = {"ball": eval_ball(labels, ball), "contacts": eval_contacts(labels, rallies), "edits": eval_edits(rallies)}
    m.processing["eval"] = {"ball_recall": out["ball"].get("recall"), "ball_precision": out["ball"].get("precision"),
                            "contact_f1": out["contacts"].get("f1"), "action_accuracy": out["contacts"].get("action_accuracy"),
                            "labeled_ball_frames": out["ball"].get("labeled_frames"),
                            "labeled_contacts": out["contacts"].get("labeled_contacts")}
    return out

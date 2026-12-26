"""Learned action classifier that improves from your corrections.

How it learns
-------------
Every detected touch stores a small feature vector (`Event.features`, see
FEATURES): where it happened, how fast/steep the ball left, what the touch
before/after it was, which touch of the possession it is, and the rule-based
guess. Your teaching signals are:

* an event you changed in the UI (action dropdown) -> `edited: true`
* an event you confirmed as right (the check button)  -> `edited: true`
* a dead ball you marked: that spot, and every touch the AI "found" after it in
  the rally, are taught as `dead` (not a touch, the rally is over)
* contacts you marked on the Label page (labels.json), matched within ±5 frames

`train()` fits a multinomial logistic regression on those labelled touches
from *every* match, and measures it with rally-grouped cross-validation
against the rules on the same held-out touches. The model only replaces the
rules if it beats them there by more than luck (and has at least MIN_LABELS
examples); otherwise the rules stay. `apply()` relabels every touch you haven't taught it, using
the stored features, so retraining takes seconds and needs no video re-run.

Corrections are also written to corrections.json in the match folder. Every
analysis of a rally starts from them (stage_events.apply_corrections), so touches you
added count as context for the touches around them, and a re-run never loses them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

RULE_ACTIONS = ["serve", "reception", "set", "attack", "block", "dig", "freeball", "overpass"]
ACTIONS = RULE_ACTIONS + ["dead"]          # what the model can answer; the rules never say "dead"
FEATURES = (
    ["is_first", "is_last", "touch_1", "touch_2", "touch_3", "touch_4plus", "same_team_prev", "same_team_next", "next_crosses",
     "dt_prev_s", "dt_next_s", "court_x", "dist_net", "depth", "behind_end", "arms_up",
     "ball_h", "out_speed", "out_vz", "in_speed", "is_serving_team", "attr_conf",
     "hit_h", "up_in", "up_out", "speed_out", "path_seen"]
    + [f"rule_{a}" for a in RULE_ACTIONS]
    + [f"prev_rule_{a}" for a in RULE_ACTIONS]
)
MIN_LABELS = 20
MATCH_TOL = 5          # frames, matching Label-page contacts to detected touches
MODEL_PATH = Path(os.environ.get("SIDEOUT_ACTION_MODEL",
                                 Path(__file__).resolve().parents[2] / "models" / "action_model.json"))


# ---------------------------------------------------------------- features
def build_features(events: list[dict], serving_team: str | None, fps: float, ball_frames: dict) -> None:
    """Attach `features` (list[float], order = FEATURES) to each rule-labelled event, in place."""
    touch = 0
    for i, e in enumerate(events):
        prev = events[i - 1] if i else None
        nxt = events[i + 1] if i + 1 < len(events) else None
        touch = 1 if prev is None or prev["team"] != e["team"] or prev["action"] == "block" else touch + 1
        cx, cy = e.get("court_xy") or (4.5, 9.0)
        b = ball_frames.get(str(e["frame"])) or [None] * 7
        bb = ball_frames.get(str(e["frame"] - 4))
        in_speed = 0.0
        if bb and b[0] is not None:
            in_speed = float(np.hypot(b[0] - bb[0], b[1] - bb[1])) * fps / 4 / 1000   # kpx/s
        f = [
            float(i == 0), float(nxt is None), *[float(min(touch, 4) == t) for t in (1, 2, 3, 4)],
            float(prev is not None and prev["team"] == e["team"]),
            float(nxt is not None and nxt["team"] == e["team"]),
            float(nxt is not None and nxt["team"] is not None and nxt["team"] != e["team"]),
            min((e["frame"] - prev["frame"]) / fps, 3.0) if prev else 3.0,
            min((nxt["frame"] - e["frame"]) / fps, 3.0) if nxt else 3.0,
            float(cx), float(e.get("dist_net") or abs(cy - 9.0)),
            float(cy if e.get("side") == "far" else 18.0 - cy) if e.get("side") else 9.0,
            float(bool(e.get("behind_end"))), float(bool(e.get("arms_up"))),
            float(b[6]) if b[6] is not None else -1.0,
            float(e.get("out_speed_kmh") or 0.0) / 100, float(e.get("out_vz") or 0.0) / 10, in_speed,
            float(serving_team is not None and e["team"] == serving_team), float(e.get("attr_conf") or 0.5),
            # where on the body, and the path before/after; typical values when it wasn't seen
            *[float(e[k]) if e.get(k) is not None else d for k, d in
              (("hit_h", .95), ("up_in", -4.0), ("up_out", 3.0), ("speed_out", 5.0))],
            float(e.get("up_out") is not None),
        ]
        f += [float(e["action"] == a) for a in RULE_ACTIONS]
        f += [float(prev is not None and prev["action"] == a) for a in RULE_ACTIONS]
        e["features"] = [round(x, 4) for x in f]
        e["rule_action"] = e["action"]


# ---------------------------------------------------------------- labels
def labelled_examples(match_dirs: list[tuple[str, dict, Path]]):
    """Yield (X row, label, group, rule label) for every touch you've taught."""
    from .evaluate import load_labels
    from .stats import dead_event
    X, y, groups, rules = [], [], [], []
    for mid, m, d in match_dirs:
        gt = {}
        for c in load_labels(d).get("contacts", []):
            if c.get("action") in ACTIONS:
                gt[int(c["frame"])] = c["action"]
        for r in m["rallies"]:
            dead = dead_event([e for e in r["events"] if e.get("edited")])
            for e in r["events"]:
                feats = e.get("features")
                if not feats or len(feats) != len(FEATURES):
                    continue
                label = e["action"] if e.get("edited") else None
                if label is None and dead and e["frame"] >= dead["frame"] - (2 if dead.get("added") else 0):
                    label = "dead"
                if label is None and gt:
                    near = [f for f in gt if abs(f - e["frame"]) <= MATCH_TOL]
                    if near:
                        label = gt[min(near, key=lambda f: abs(f - e["frame"]))]
                if label is None:
                    continue
                X.append(feats)
                y.append(ACTIONS.index(label))
                groups.append(f"{mid}:{r['id']}")
                rules.append(ACTIONS.index(e.get("rule_action") or e["action"]))
    return np.array(X, dtype=float), np.array(y), np.array(groups), np.array(rules)


# ---------------------------------------------------------------- model
def _fit(X, y, l2=1.0, iters=600, lr=0.5):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    K = len(ACTIONS)
    W, b = np.zeros((Z.shape[1], K)), np.zeros(K)
    Y = np.eye(K)[y]
    # class weights so a handful of blocks isn't drowned by serves
    cw = np.bincount(y, minlength=K).astype(float)
    cw = np.where(cw > 0, len(y) / (K * np.maximum(cw, 1)), 0.0)
    sw = cw[y][:, None]
    for _ in range(iters):
        P = _softmax(Z @ W + b)
        G = (P - Y) * sw / len(y)
        W -= lr * (Z.T @ G + l2 * W / len(y))
        b -= lr * G.sum(0)
    return {"W": W, "b": b, "mu": mu, "sd": sd}


def _softmax(S):
    S = S - S.max(1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(1, keepdims=True)


def _predict(model, X):
    return _softmax(((X - model["mu"]) / model["sd"]) @ model["W"] + model["b"])


def train(match_dirs: list[tuple[str, dict, Path]], folds: int = 5, path: Path = MODEL_PATH) -> dict:
    X, y, groups, rules = labelled_examples(match_dirs)
    n = len(y)
    # The rules can never answer "dead", so dead balls are scored separately: otherwise a
    # model that only learned "dead" would look better while naming real touches worse.
    real = y != ACTIONS.index("dead")
    acc = lambda p, mask: round(float((p == y)[mask].mean()), 3) if mask.any() else None  # noqa: E731
    report = {"labels": int(n), "by_action": {a: int((y == i).sum()) for i, a in enumerate(ACTIONS)},
              "real_touches": int(real.sum()), "rules_accuracy": acc(rules, real) if n else None}
    if real.sum() < MIN_LABELS:
        report.update(active=False, reason=f"need at least {MIN_LABELS} taught touches, not counting dead balls "
                                           f"(have {int(real.sum())})")
        _save(None, report, path)
        return report
    # rally-grouped cross-validation: never test on a rally the model trained on
    ug = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(ug)
    fold_of = {g: i % folds for i, g in enumerate(ug)}
    fid = np.array([fold_of[g] for g in groups])
    pred = np.empty(n, dtype=int)
    for k in range(min(folds, len(ug))):
        tr, te = fid != k, fid == k
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            pred[te] = rules[te]
            continue
        pred[te] = _predict(_fit(X[tr], y[tr]), X[te]).argmax(1)
    cv_acc = acc(pred, real)
    confusion = {}
    for g, p in zip(y, pred):
        if g != p:
            k = f"{ACTIONS[g]}→{ACTIONS[p]}"
            confusion[k] = confusion.get(k, 0) + 1
    model = _fit(X, y)
    # Only the touches where exactly one of them is right tell the two apart. With few of
    # those a lead is luck, so it has to be bigger than chance would usually give (~95%).
    won = int(((pred == y) & (rules != y) & real).sum())
    lost = int(((pred != y) & (rules == y) & real).sum())
    active = won - lost >= 1.65 * max(won + lost, 1) ** 0.5
    report.update(model_accuracy=cv_acc, dead_accuracy=acc(pred, ~real), active=bool(active),
                  mistakes=dict(sorted(confusion.items(), key=lambda kv: -kv[1])[:8]),
                  reason="the learned model names real touches better than the rules, so it's switched on" if active
                  else "the learned model isn't clearly better than the rules at naming real touches yet, so the rules stay on: keep teaching")
    _save(model, report, path)
    return report


def _save(model, report, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"features": FEATURES, "actions": ACTIONS, "report": report}
    if model is not None:
        out["model"] = {k: v.tolist() for k, v in model.items()}
    path.write_text(json.dumps(out))


def load(path: Path = MODEL_PATH) -> dict | None:
    if not path.is_file():
        return None
    d = json.loads(path.read_text())
    if d.get("features") != FEATURES or d.get("actions") != ACTIONS:
        return None
    if "model" in d:
        d["model"] = {k: np.array(v) for k, v in d["model"].items()}
    return d


def status(path: Path = MODEL_PATH) -> dict:
    d = load(path)
    return d["report"] if d else {"labels": 0, "active": False, "reason": "not trained yet"}


# ---------------------------------------------------------------- apply
def apply(rallies: list[dict], saved: dict | None) -> int:
    """Relabel untaught touches with the model (or restore the rules if it's inactive)."""
    from .stage_events import finish_rally
    use = saved is not None and saved["report"].get("active") and "model" in saved
    changed = 0
    for r in rallies:
        evs = r["events"]
        for e in evs:
            if e.get("edited") or not e.get("features"):
                continue
            before = e["action"]
            if use:
                p = _predict(saved["model"], np.array([e["features"]]))[0]
                k = int(p.argmax())
                e["action"], e["confidence"] = ACTIONS[k], round(float(p[k]), 2)
                e["model"] = "learned"
            else:
                e["action"] = e.get("rule_action") or e["action"]
                e["model"] = "rules"
            if e["action"] != before:
                changed += 1
                e["subtype"] = ("spike" if (e.get("out_speed_kmh") or 0) >= 40 else "tip") if e["action"] == "attack" else None
                if e["action"] != "reception":
                    e["rating"] = None
            e["flagged"] = e["confidence"] < 0.5
        finish_rally(r)
    return changed


# ---------------------------------------------------------------- corrections
def corrections_path(d: Path) -> Path:
    return d / "corrections.json"


def load_corrections(d: Path) -> list[dict]:
    p = corrections_path(d)
    return json.loads(p.read_text()) if p.is_file() else []


def save_corrections(d: Path, cs: list[dict]) -> None:
    p = corrections_path(d)
    if not cs and not p.is_file():
        return
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(cs, key=lambda c: c["frame"]), indent=0))
    tmp.replace(p)


def record(d: Path, frame: int, **kw) -> None:
    """Remember a correction by frame so re-running detection keeps it."""
    # a mark you added is its own thing, not a correction of the touch next to it
    added = bool(kw.get("added"))
    cs = load_corrections(d)
    same = [c for c in cs if abs(c["frame"] - frame) <= 1 and bool(c.get("added")) == added]
    cs = [c for c in cs if not any(c is s for s in same)]
    if not (added and kw.get("deleted")):           # removing your own mark: just forget it
        where = {k: c[k] for c in same for k in ("xy", "player_track") if k in c}
        cs.append({"frame": int(frame), **where, **{k: v for k, v in kw.items() if v is not None}})
    save_corrections(d, cs)


def forget(d: Path, frame: int, action: str) -> None:
    """Drop one correction, as if you had never made it."""
    save_corrections(d, [c for c in load_corrections(d) if not (c["frame"] == frame and c.get("action") == action)])


def rally_corrections(cs: list[dict], rallies: list, i: int) -> list[dict]:
    """The corrections that belong to rally i. What you add may sit in the pause after the
    detected end (the ball often goes dead there), up to the next rally."""
    get = (lambda r, k: r[k]) if isinstance(rallies[i], dict) else getattr
    lo, hi = get(rallies[i], "start_frame"), get(rallies[i], "end_frame")
    if i + 1 < len(rallies):
        hi = max(hi, get(rallies[i + 1], "start_frame") - 1)
    if i and get(rallies[i - 1], "end_frame") >= lo:
        lo = get(rallies[i - 1], "end_frame") + 1
    return [c for c in cs if lo <= c["frame"] <= hi]


def retrain_all(store) -> dict:
    """Train on all matches, relabel every match, recompute stats. Used by CLI + API."""
    from . import jobs
    from .schema import Rally
    from .stage_stats import recompute
    loaded = []
    for mid in store.list_ids():
        job = jobs.read(mid)
        if job and job["state"] != "done":
            continue                # still being analyzed: saving it here would clash with that
        m = store.load(mid)
        loaded.append((mid, m))
    report = train([(mid, m.model_dump(), store.match_dir(mid)) for mid, m in loaded])
    saved = load()
    report["relabelled"] = {}
    for mid, m in loaded:
        rallies = [r.model_dump() for r in m.rallies]
        report["relabelled"][mid] = apply(rallies, saved)
        m.rallies = [Rally(**r) for r in rallies]
        recompute(m)
        store.save(m)
    return report

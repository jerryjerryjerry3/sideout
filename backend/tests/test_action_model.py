import json

import numpy as np

from sideout import action_model as am


def _event(rng, truth, rule, edited, frame):
    f = list(rng.normal(size=len(am.FEATURES)))
    # a learnable signal the rules miss: touch_idx says what it really is
    for t, a in ((1, "reception"), (2, "set"), (3, "attack")):
        f[am.FEATURES.index(f"touch_{t}")] = float(truth == a)
    for a in am.RULE_ACTIONS:
        f[am.FEATURES.index(f"rule_{a}")] = float(a == rule)
    return {"frame": frame, "action": truth if edited else rule, "rule_action": rule, "team": "A",
            "confidence": 0.4, "edited": edited, "flagged": True, "features": f}


def _match(rng, n_rallies=30, edited=True):
    rallies = []
    for r in range(n_rallies):
        evs = []
        for j, truth in enumerate(["reception", "set", "attack"]):
            rule = truth if rng.random() < 0.5 else "overpass"     # rules are right half the time
            evs.append(_event(rng, truth, rule, edited, r * 100 + j * 10))
        rallies.append({"id": r, "start_frame": r * 100, "end_frame": r * 100 + 90, "events": evs})
    return {"rallies": rallies}


def test_learns_from_corrections_and_beats_rules(tmp_path):
    rng = np.random.default_rng(1)
    m = _match(rng)
    rep = am.train([("m", m, tmp_path)], path=tmp_path / "model.json")
    assert rep["labels"] == 90
    assert rep["model_accuracy"] > rep["rules_accuracy"] + 0.2
    assert rep["active"]
    # untaught touches get relabelled by the model
    new = _match(np.random.default_rng(2), n_rallies=5, edited=False)
    am.apply(new["rallies"], am.load(tmp_path / "model.json"))
    got = [e["action"] for r in new["rallies"] for e in r["events"]]
    assert got == ["reception", "set", "attack"] * 5
    assert all(e["model"] == "learned" for r in new["rallies"] for e in r["events"])


def test_too_few_labels_keeps_rules(tmp_path):
    m = _match(np.random.default_rng(3), n_rallies=3)
    rep = am.train([("m", m, tmp_path)], path=tmp_path / "model.json")
    assert not rep["active"]
    new = _match(np.random.default_rng(4), n_rallies=2, edited=False)
    am.apply(new["rallies"], am.load(tmp_path / "model.json"))
    assert all(e["action"] == e["rule_action"] for r in new["rallies"] for e in r["events"])


def test_label_page_contacts_count_as_teaching(tmp_path):
    m = _match(np.random.default_rng(5), n_rallies=10, edited=False)
    (tmp_path / "labels.json").write_text(json.dumps({"ball": {}, "contacts": [
        {"frame": e["frame"] + 2, "action": "set"} for r in m["rallies"] for e in r["events"]]}))
    X, y, *_ = am.labelled_examples([("m", m, tmp_path)])
    assert len(y) == 30 and set(y) == {am.ACTIONS.index("set")}


def test_dead_mark_teaches_itself_and_everything_after(tmp_path):
    ev = _match(np.random.default_rng(6), n_rallies=1, edited=False)["rallies"][0]["events"]   # frames 0, 10, 20
    ev.append({"frame": 9, "action": "dead", "edited": True, "added": True, "confidence": 1.0})
    _, y, *_ = am.labelled_examples([("m", {"rallies": [{"id": 0, "events": ev}]}, tmp_path)])
    assert [am.ACTIONS[i] for i in y] == ["dead", "dead"]      # the touch at 0 stays untaught


def test_dead_ball_ends_the_rally_in_stats():
    from sideout import stats
    from sideout.stage_events import end_of_rally
    ev = [{"frame": 1, "action": "serve", "team": "A"}, {"frame": 2, "action": "attack", "team": "B", "player_track": 7},
          {"frame": 3, "action": "dead", "edited": True}, {"frame": 4, "action": "dig", "team": "A", "player_track": 9}]
    r = {"id": 0, "winner": "B", "serving_team": "A", "scored": True, "events": ev}
    t = stats.compute([r])["teams"]
    assert t["B"]["kills"] == 1 and t["A"]["digs"] == 0
    assert end_of_rally(ev, r)[1] == "kill"
    # an unsure guess by the model must not cut a rally short
    ev[2] = {"frame": 3, "action": "dead", "confidence": 0.3}
    assert stats.compute([r])["teams"]["A"]["digs"] == 1


def test_knowing_only_dead_balls_does_not_switch_the_model_on(tmp_path):
    rng = np.random.default_rng(7)
    rallies = []
    for r in range(30):
        evs = [_event(rng, "set", "set", True, r * 100), _event(rng, "attack", "attack", True, r * 100 + 10)]
        for e in evs:                                          # real touches: rules always right
            e["features"] = list(rng.normal(size=len(am.FEATURES)))
        dead = _event(rng, "set", "dig", True, r * 100 + 20)
        dead["action"] = "dead"
        dead["features"][am.FEATURES.index("is_last")] = 20.0  # dead balls: easy for the model
        rallies.append({"id": r, "events": evs + [dead]})
    rep = am.train([("m", {"rallies": rallies}, tmp_path)], path=tmp_path / "model.json")
    assert rep["real_touches"] == 60 and rep["rules_accuracy"] == 1.0
    assert rep["dead_accuracy"] > 0.9 and not rep["active"]


def test_winning_block_marked_by_hand_counts_as_a_solo():
    from sideout import stats
    r = {"id": 0, "winner": "B", "serving_team": "A", "scored": True,
         "events": [{"frame": 1, "action": "attack", "team": "A"}, {"frame": 2, "action": "block", "team": "B", "n_blockers": None}]}
    assert stats.compute([r])["teams"]["B"]["block_solos"] == 1


def test_a_small_lead_is_luck_and_does_not_switch_the_model_on(tmp_path, monkeypatch):
    m = _match(np.random.default_rng(8), n_rallies=10)                    # 30 touches, rules right about half the time
    X, y, g, rules = am.labelled_examples([("m", m, tmp_path)])
    wrong = np.flatnonzero(rules != y)
    for extra, on in ((2, False), (len(wrong), True)):                    # right where the rules are, plus `extra`
        guess = rules.copy()
        guess[wrong[:extra]] = y[wrong[:extra]]
        key = {tuple(np.round(x, 6)): k for x, k in zip(X, guess)}
        monkeypatch.setattr(am, "_predict", lambda model, Z: np.eye(len(am.ACTIONS))[[key[tuple(np.round(z, 6))] for z in Z]])
        rep = am.train([("m", m, tmp_path)], path=tmp_path / "x.json")
        assert rep["model_accuracy"] > rep["rules_accuracy"] and rep["active"] is on

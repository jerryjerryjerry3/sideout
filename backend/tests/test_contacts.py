"""Touch detection on synthetic ball paths, and how corrections are merged in."""
import json

import numpy as np

from sideout import action_model as am
from sideout import contacts as C
from sideout import stage_events as se

FPS, H = 30, 200


def player(pid, x, y, team="A", cy=14.0):
    """Standing player, feet at (x, y), forearms out in front at waist height."""
    kp = np.tile([x, y - .5 * H], (17, 1)).astype(float)
    kp[0] = [x, y - .92 * H]
    for j, (dx, dy) in {5: (-25, .8), 6: (25, .8), 7: (-15, .62), 8: (25, .62), 9: (30, .55), 10: (35, .55),
                        11: (-15, .5), 12: (15, .5), 13: (-15, .27), 14: (15, .27), 15: (-15, .03), 16: (15, .03)}.items():
        kp[j] = [x + dx, y - dy * H]
    return [pid, team, x - 40, y - H, x + 45, y, .9, 4.5, cy, True, kp.ravel().tolist(), [90] * 17]


def flight(f0, p0, v0, n):
    g = 9.81 / FPS ** 2 / C.PLAYER_M * H
    return {str(f0 + t): [p0[0] + v0[0] * t, p0[1] + v0[1] * t + .5 * g * t * t, .9, 1, None, None, None] for t in range(n)}


def bounce_off(x, y, hide=0, lose=False):
    """Ball flies in to (x, y) at frame 20 and leaves upwards; `hide` frames around it untracked."""
    g = 9.81 / FPS ** 2 / C.PLAYER_M * H
    vin = np.array([9.0, 4.0])
    start = np.array([x, y]) - vin * 20 - np.array([0, .5 * g * 400])
    fr = flight(0, start, vin, 20)
    fr.update({} if lose else flight(20, (x, y), (4.0, -11.0), 25))
    return {k: v for k, v in fr.items() if abs(int(k) - 20) > hide or not hide}


def test_touch_is_marked_when_path_bends_at_the_arms():
    p = player(7, 600, 600)
    got = C.detect(bounce_off(632, 490), lambda f: [p], 0, 60, FPS)
    assert [c["player"][0] for c in got] == [7] and abs(got[0]["frame"] - 20) <= 2


def test_touch_is_found_while_the_ball_is_hidden():
    p = player(7, 600, 600)
    got = C.detect(bounce_off(632, 490, hide=4), lambda f: [p], 0, 60, FPS)
    assert len(got) == 1 and abs(got[0]["frame"] - 20) <= 4


def test_passing_a_player_without_changing_path_is_not_a_touch():
    p = player(7, 600, 600)
    fr = flight(0, (400, 480), (10, -3), 45)
    assert any(C.closest_player(v[:2], [p])[0] for v in fr.values())        # it does cross the player
    assert C.detect(fr, lambda f: [p], 0, 60, FPS) == []


def test_bouncing_off_the_floor_away_from_everyone_is_not_a_touch():
    assert C.detect(bounce_off(1000, 590), lambda f: [player(7, 600, 600)], 0, 60, FPS) == []


class _Shot:
    far_team, near_team = "B", "A"


class _Ctx:
    fps = FPS
    ball = {"frames": {}}
    shots = {}

    def __init__(self, players):
        self.tracks = lambda f: players


def _touch(f, pid=7):
    return {"frame": f, "player_track": pid, "team": "A", "court_xy": [4.5, 14.0], "side": "near"}


def test_corrections_follow_the_nearest_touch_one_each():
    ctx = _Ctx([player(7, 600, 600)])
    out, marks, cs = se.apply_corrections(ctx, _Shot, [_touch(100), _touch(110), _touch(140)], [
        {"frame": 104, "action": "set", "team": "B"}, {"frame": 111, "action": "attack", "team": "A"},
        {"frame": 138, "deleted": True}, {"frame": 170, "action": "dead", "added": True}])
    assert [(c["frame"], c["taught"]["action"], c["team"]) for c in out] == [(100, "set", "B"), (110, "attack", "A")]
    assert [c["frame"] for c in marks] == [170]
    assert [c["frame"] for c in cs] == [100, 110, 140, 170]


def test_missed_touch_you_add_gets_the_player_you_clicked_and_can_teach():
    ctx = _Ctx([player(7, 600, 600), player(9, 300, 300, "B", cy=4.0)])
    rd = {"id": 0, "shot": None, "serving_team": "A", "start_frame": 0, "end_frame": 200, "winner": "A", "scored": True}
    rd, _, _ = se.analyze_rally(ctx, rd, [{"frame": 50, "action": "reception", "xy": [310, 200], "added": True}])
    e, = rd["events"]
    assert (e["player_track"], e["action"], e["edited"], e["added"]) == (9, "reception", True, True)
    X, y, *_ = am.labelled_examples([("m", {"rallies": [rd]}, __import__("pathlib").Path("/nonexistent"))])
    assert [am.ACTIONS[i] for i in y] == ["reception"] and X.shape[1] == len(am.FEATURES)


def test_recorded_corrections_can_be_undone_without_touching_a_neighbour(tmp_path):
    am.record(tmp_path, 104, action="attack", team="A")
    am.record(tmp_path, 105, action="dead", added=True)
    am.record(tmp_path, 130, action="set", xy=[5, 6], added=True)
    am.record(tmp_path, 130, action="dig", added=True)                     # changing it keeps where it was
    am.record(tmp_path, 105, deleted=True, added=True)
    assert json.loads((tmp_path / "corrections.json").read_text()) == [
        {"frame": 104, "action": "attack", "team": "A"}, {"frame": 130, "xy": [5, 6], "action": "dig", "added": True}]


def test_a_mark_in_the_pause_belongs_to_the_rally_before():
    rs = [{"start_frame": 0, "end_frame": 90}, {"start_frame": 120, "end_frame": 200}]
    cs = [{"frame": 100}, {"frame": 121}]
    assert am.rally_corrections(cs, rs, 0) == [cs[0]] and am.rally_corrections(cs, rs, 1) == [cs[1]]


def test_every_event_is_complete_enough_to_save():
    from sideout.schema import Event
    ctx = _Ctx([player(7, 600, 600)])
    rd = {"id": 0, "shot": None, "serving_team": "A", "start_frame": 0, "end_frame": 200, "winner": "A", "scored": True}
    rd, _, _ = se.analyze_rally(ctx, rd, [{"frame": 50, "action": "set", "xy": [600, 500], "added": True},
                                          {"frame": 90, "action": "dead", "added": True}])
    se.finish_rally(rd)
    assert [Event(**e).action for e in rd["events"]] == ["set", "dead"] and all("flagged" in e for e in rd["events"])


def test_bounces_before_the_serve_are_not_touches():
    srv = player(3, 500, 640, cy=18.6)
    rest = {str(f): [530, 560 + 60 * (f % 2), .9, 1, None, None, None] for f in range(0, 40)}        # bouncing it
    toss = flight(40, (530, 520), (0, -9), 22)
    away = flight(62, (535, 430), (9, -6), 60)
    s = C.find_serve({**rest, **toss, **away}, lambda f: [srv], 0, 125, FPS, "near")
    assert s["player"][0] == 3 and 55 <= s["frame"] <= 75
    assert C.find_serve({**rest, **toss, **away}, lambda f: [srv], 0, 125, FPS, "far") is None

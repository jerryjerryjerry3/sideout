from sideout.stage_events import classify_rally, end_of_rally
from sideout.stats import add_rotations, compute, heatmaps


def ev(action, team, pid, **kw):
    return {"action": action, "team": team, "player_track": pid, "confidence": 0.9, **kw}


def rally(i, srv, winner, events, set_number=1):
    return {"id": i, "serving_team": srv, "winner": winner, "events": events, "set_number": set_number}


RALLIES = [
    # A serves, B passes 3, sets, kills
    rally(0, "A", "B", [ev("serve", "A", 1), ev("reception", "B", 10, rating=3, court_xy=[2, 14]),
                        ev("set", "B", 11), ev("attack", "B", 12, court_xy=[1, 10])]),
    # B serves an ace
    rally(1, "B", "B", [ev("serve", "B", 12)]),
    # B service error
    rally(2, "B", "A", [ev("serve", "B", 12)]),
    # A serves, B passes 1, B attack blocked by A (solo) for a point
    rally(3, "A", "A", [ev("serve", "A", 2), ev("reception", "B", 10, rating=1), ev("set", "B", 11),
                        ev("attack", "B", 12), ev("block", "A", 3)]),
    # A serves, B receives (2), B attacks, A digs, A sets, A attack out
    rally(4, "A", "B", [ev("serve", "A", 2), ev("reception", "B", 13, rating=2), ev("set", "B", 11),
                        ev("attack", "B", 12), ev("dig", "A", 4, court_xy=[7, 2]), ev("set", "A", 5),
                        ev("attack", "A", 6)]),
    # replay: not scored, must be ignored
    {**rally(5, "B", None, [ev("serve", "B", 12)]), "scored": False},
]


def test_team_totals():
    s = compute([dict(r) for r in RALLIES])["teams"]
    A, B = s["A"], s["B"]
    assert B["kills"] == 1 and B["attempts"] == 3 and B["attack_errors"] == 1   # rally 3 blocked
    assert B["hitting_pct"] == round((1 - 1) / 3, 3)
    assert A["attempts"] == 1 and A["attack_errors"] == 1 and A["hitting_pct"] == -1.0
    assert B["aces"] == 1 and B["service_errors"] == 1 and B["serves"] == 2
    assert A["serves"] == 3 and A["aces"] == 0 and A["service_errors"] == 0
    assert B["receptions"] == 3 and B["reception_avg"] == 2.0
    assert A["digs"] == 1
    assert A["block_solos"] == 1 and A["total_blocks"] == 1
    assert B["set_assists"] == 1                  # only the set before the rally-0 kill
    assert A["points"] == 1 and B["points"] == 2


def test_sideout_and_point_scoring():
    s = compute([dict(r) for r in RALLIES])["teams"]
    # A served rallies 0, 3, 4 → won 1 ; B received those → won 2
    assert s["A"]["point_scoring_pct"] == round(1 / 3, 3)
    assert s["B"]["sideout_pct"] == round(2 / 3, 3)
    # B served 1, 2 → won 1 ; A received → won 1
    assert s["B"]["point_scoring_pct"] == 0.5 and s["A"]["sideout_pct"] == 0.5


def test_player_stats_and_set_filter():
    rs = [dict(r) for r in RALLIES] + [rally(9, "A", "A", [ev("serve", "A", 1)], set_number=2)]
    st = compute(rs)
    assert st["players"]["12"]["kills"] == 1 and st["players"]["12"]["aces"] == 1
    assert st["players"]["1"]["aces"] == 1
    s2 = compute(rs, filt={"set": 2})["teams"]
    assert s2["A"]["aces"] == 1 and s2["B"]["attempts"] == 0


def test_edit_recomputes():
    rs = [dict(r) for r in RALLIES]
    before = compute(rs)["teams"]["B"]["kills"]
    rs[0]["events"][-1]["action"] = "freeball"      # user corrects the kill to a freeball
    after = compute(rs)["teams"]["B"]["kills"]
    assert before == 1 and after == 0


def test_rotations():
    rs = [{"set_number": 1, "serving_team": t} for t in ["A", "A", "B", "B", "A", "B"]]
    add_rotations(rs)
    assert [r["rotations"] for r in rs] == [
        {"A": 1, "B": 1}, {"A": 1, "B": 1}, {"A": 1, "B": 2}, {"A": 1, "B": 2},
        {"A": 2, "B": 2}, {"A": 2, "B": 3}]
    rs.append({"set_number": 2, "serving_team": "B"})
    add_rotations(rs)
    assert rs[-1]["rotations"] == {"A": 1, "B": 1}


def test_heatmap_points():
    h = heatmaps([dict(r) for r in RALLIES])
    assert {"x": 2, "y": 14} .items() <= h["serve_landing"][0].items()
    assert len(h["digs"]) == 1 and h["digs"][0]["team"] == "A"


def c(frame, team, **kw):
    return {"frame": frame, "team": team, "attr_conf": 0.9, "dist_net": 4.0, "arms_up": False,
            "behind_end": False, "out_speed_kmh": None, "out_vz": None, **kw}


def test_classify_basic_rally():
    cs = [c(0, "A", behind_end=True), c(40, "B"), c(70, "B", dist_net=0.5), c(95, "B", out_speed_kmh=80, dist_net=2.5),
          c(105, "A", dist_net=0.4, arms_up=True)]
    evs = classify_rally(cs, "A", 30)
    assert [e["action"] for e in evs] == ["serve", "reception", "set", "attack", "block"]
    w, reason, _ = end_of_rally(evs, {"winner": "A"})
    assert w == "A" and reason == "block point"


def test_classify_dig_and_freeball():
    cs = [c(0, "A"), c(40, "B"), c(70, "B"), c(100, "B", out_speed_kmh=20, dist_net=6.0), c(140, "A")]
    evs = classify_rally(cs, "A", 30)
    assert [e["action"] for e in evs] == ["serve", "reception", "set", "freeball", "dig"]
    assert all(0 <= e["confidence"] <= 1 for e in evs)


def test_a_missed_touch_does_not_shift_the_labels_after_it():
    # pass not detected: the overhead touch near the net is still a set, the hard one an attack
    cs = [c(0, "A", behind_end=True), c(75, "B", dist_net=1.5, hit_h=1.08, up_out=4.0, speed_out=4.5),
          c(110, "B", dist_net=2.0, hit_h=1.2, up_out=-5.0, speed_out=16.0), c(125, "A", dist_net=6.0, hit_h=.5, up_out=7.0, speed_out=7.5)]
    assert [e["action"] for e in classify_rally(cs, "A", 30)] == ["serve", "set", "attack", "dig"]

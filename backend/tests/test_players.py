import numpy as np

from sideout.stage_players import CutDetector, assign_teams, classify_roles, team_for_track


def test_cut_detector_flags_hard_cut_only():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)
    b = rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)
    cd = CutDetector()
    flags = [cd(i, a) for i in range(20)] + [cd(20, b)] + [cd(21 + i, b) for i in range(5)]
    assert flags[20] and sum(flags) == 1


def test_roles():
    rng = np.random.default_rng(1)
    player = np.c_[rng.uniform(1, 8, 200), rng.uniform(10, 17, 200)]
    ref = np.c_[np.full(200, -1.0) + rng.normal(0, .05, 200), np.full(200, 9.0) + rng.normal(0, .05, 200)]
    line_judge = np.c_[np.full(200, 10.5), np.full(200, 18.5)] + rng.normal(0, .1, (200, 2))
    r = classify_roles({1: player, 2: ref, 3: line_judge, 4: player[:5]})
    assert r == {1: "player", 2: "official", 3: "official", 4: "noise"}


def test_assign_teams_follows_colours_across_side_switch():
    navy, red = np.array([30., 5, -20]), np.array([50., 50, 30])
    cols = {(0, "far"): navy, (0, "near"): red, (1, "far"): navy + 2, (1, "near"): red - 2,
            (2, "far"): red + 1, (2, "near"): navy - 1}          # teams switch ends in shot 2
    a, c = assign_teams(cols)
    assert a[(0, "far")] == "A" and a[(2, "near")] == "A" and a[(2, "far")] == "B"
    assert np.linalg.norm(c[0] - navy) < 5


def test_team_for_track_colour_vs_side():
    c = np.array([[30., 5, -20], [50., 50, 30]])
    assert team_for_track(np.array([31., 5, -19]), c, "B") == "A"      # colour decisive
    assert team_for_track(np.array([40., 27, 5]), c, "B") == "B"       # ambiguous → side

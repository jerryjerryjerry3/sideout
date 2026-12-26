from sideout.score import (Reading, apply_point, fill_states, is_valid_state, parse_scoreboard,
                           point_winner, reachable, reconcile, rotations, servers,
                           winners_from_states)


def test_apply_point_basic_and_set_end():
    assert apply_point((0, 0, 0, 0), "A") == (0, 0, 1, 0)
    assert apply_point((0, 0, 24, 23), "A") == (1, 0, 0, 0)       # 25-23 ends the set
    assert apply_point((0, 0, 24, 24), "A") == (0, 0, 25, 24)     # deuce: need 2
    assert apply_point((0, 0, 25, 24), "A") == (1, 0, 0, 0)
    assert apply_point((2, 2, 14, 13), "B") == (2, 2, 14, 14)     # 5th set to 15
    assert apply_point((2, 2, 14, 13), "A") == (3, 2, 0, 0)


def test_point_winner():
    assert point_winner((0, 0, 3, 4), (0, 0, 4, 4)) == "A"
    assert point_winner((0, 0, 3, 4), (0, 0, 3, 5)) == "B"
    assert point_winner((0, 0, 3, 4), (0, 0, 5, 4)) is None       # +2: invalid
    assert point_winner((1, 0, 23, 24), (1, 1, 0, 0)) == "B"


def test_validity():
    assert is_valid_state((0, 0, 12, 10))
    assert not is_valid_state((0, 0, 26, 20))                     # set already over
    assert not is_valid_state((4, 0, 0, 0))


def test_parse_scoreboard_variants():
    assert parse_scoreboard("USA Z6 (0) 02-02 (0) Z3 Bul") == ((0, 0, 2, 2), (6, 3))
    # EasyOCR misreads 'Z' as '2' and drops spaces
    assert parse_scoreboard("USA 26 (0) 10-08 (0) 25 Bul")[0] == (0, 0, 10, 8)
    assert parse_scoreboard("24 (1) 04-05 (2) 21")[0] == (1, 2, 4, 5)
    assert parse_scoreboard("garbage")[0] is None
    assert parse_scoreboard("(0) 31-02 (0)")[0] is None           # 31-2 can't be in progress


def test_reconcile_rejects_misreads():
    readings = [Reading(0, (0, 0, 0, 0), 1), Reading(1, (0, 0, 1, 0), 1),
                Reading(2, (0, 0, 7, 0), 1),        # misread: unreachable in 1 rally
                Reading(3, (0, 0, 2, 1), 1)]
    st = reconcile(readings, 3)
    assert st == [(0, 0, 0, 0), (0, 0, 1, 0), None, (0, 0, 2, 1)]
    w = winners_from_states(st)
    assert w == ["A", None, None]
    st2, w2 = fill_states(st, ["A", "A", "B"])
    assert st2[2] == (0, 0, 2, 0) and w2 == ["A", "A", "B"]


def test_reachable():
    assert reachable((0, 0, 0, 0), (0, 0, 2, 1), 3)
    assert not reachable((0, 0, 0, 0), (0, 0, 2, 1), 2)


def test_servers_and_rotation():
    w = ["A", "A", "B", "B", "A"]
    s = servers(w, "A")
    assert s == ["A", "A", "A", "B", "B"]
    r = rotations(w, s, (1, 1))
    # B sides out on rally 3 → B rotates; A sides out on rally 5 → A rotates after
    assert r == [(1, 1), (1, 1), (1, 1), (1, 2), (1, 2)]


def test_reconcile_allows_no_point_windows():
    from sideout.score import NO_POINT
    # window 1 is a replay: score unchanged
    readings = [Reading(0, (0, 0, 2, 1), 1), Reading(1, (0, 0, 2, 1), 1), Reading(2, (0, 0, 2, 2), 1),
                Reading(3, (0, 0, 3, 2), 1)]
    st = reconcile(readings, 3, start=(0, 0, 2, 1))
    assert st == [(0, 0, 2, 1), (0, 0, 2, 1), (0, 0, 2, 2), (0, 0, 3, 2)]
    assert winners_from_states(st) == [NO_POINT, "B", "A"]
    assert servers([NO_POINT, "B", "A"], "A") == ["A", "A", "B"]


def test_score_on_screen_during_a_rally_is_the_score_before_it(tmp_path):
    """Rallies show 1-0 (A serving), 1-1 (B serving), 2-1 (A serving): B won the first, A the second."""
    from types import SimpleNamespace as N
    from sideout.stage_rallies import score_rallies
    m = N(shots=[N(id=i, start=i * 300, end=i * 300 + 299, far_team="A", near_team="B") for i in range(3)], match=N(fps=30))
    win = [{"shot": i, "start": i * 300, "end": i * 300 + 200} for i in range(3)]
    ocr = [{"rally": i, "when": w, "conf": .9, "state": [0, 0, *st]} for i, st in enumerate([(1, 0), (1, 1), (2, 1)]) for w in ("start", "end")]
    r = score_rallies(m, win, ocr, ["A", "B", "A"], {}, lambda f: [], log=lambda *_: None)["rallies"]
    assert [x["score_before"] for x in r] == [[1, 0], [1, 1], [2, 1]]
    assert [x["winner"] for x in r] == ["B", "A", None] and [x["serving_team"] for x in r] == ["A", "B", "A"]


def test_underline_side():
    import numpy as np
    from sideout.stage_rallies import underlined_side
    for x, want in ((614, "A"), (653, "B")):
        im = np.zeros((720, 1280, 3), np.uint8)
        im[10:27, 600:612] = 255                                 # a digit
        im[30:32, x:x + 14] = 255
        assert underlined_side(im) == want
    assert underlined_side(np.zeros((720, 1280, 3), np.uint8)) is None


def test_digits_only_read_and_team_order():
    from sideout.score import parse_score_digits
    from sideout.stage_rallies import team_order
    assert parse_score_digits("75 (1 ) 18-16 (0) 74") == (1, 0, 18, 16)
    assert parse_score_digits("73 (2 ) 22_20 (0) 76") == (2, 0, 22, 20)
    assert parse_score_digits("-75 09-10 (0) 76") is None
    raw = [{"text": "CAN 71 (0) 0o 00 0) 71 Tan"}] * 6
    assert team_order(raw, ["Japan", "Canada"]) is True and team_order(raw, ["Canada", "Japan"]) is False


def test_an_unreadable_underline_is_ignored():
    from types import SimpleNamespace as N
    from sideout.stage_rallies import score_rallies
    n = 14
    m = N(shots=[N(id=i, start=i * 300, end=i * 300 + 299, far_team="A", near_team="B") for i in range(n)], match=N(fps=30))
    win = [{"shot": i, "start": i * 300, "end": i * 300 + 200} for i in range(n)]
    ocr = [{"rally": i, "when": "start", "conf": .9, "state": [0, 0, i, 0]} for i in range(n)]      # A wins every point
    r = score_rallies(m, win, ocr, ["B"] * n, {}, lambda f: [], log=lambda *_: None)["rallies"]
    assert [x["serving_team"] for x in r[1:]] == ["A"] * (n - 1)

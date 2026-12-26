from sideout.evaluate import eval_ball, eval_contacts


def test_eval_ball():
    ball = {"frames": {"1": [100, 100, .9, 1, None, None, None], "2": [300, 300, .9, 1, None, None, None],
                       "3": [0, 0, .2, 0, None, None, None], "4": [50, 50, .9, 1, None, None, None]}}
    labels = {"ball": {"1": [105, 100], "2": [100, 100], "3": [10, 10], "4": None, "5": None}}
    r = eval_ball(labels, ball)
    # f1 TP; f2 far → FP+FN; f3 not observed → FN; f4 observed but no ball → FP
    assert r["labeled_visible"] == 3 and r["recall"] == round(1 / 3, 3) and r["precision"] == round(1 / 3, 3)


def test_eval_contacts():
    rallies = [{"events": [{"frame": 100, "action": "serve", "team": "A"}, {"frame": 140, "action": "set", "team": "B"},
                           {"frame": 300, "action": "dig", "team": "A"}]}]
    labels = {"contacts": [{"frame": 102, "action": "serve", "team": "A"}, {"frame": 138, "action": "reception", "team": "B"},
                           {"frame": 200, "action": "set", "team": "B"}]}
    r = eval_contacts(labels, rallies)
    assert r["matched"] == 2 and r["recall"] == round(2 / 3, 3) and r["action_accuracy"] == 0.5 and r["team_accuracy"] == 1.0

import json
import subprocess

from sideout.gitsync import save_training


def git(repo, *a):
    return subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def test_retrain_commits_only_training_and_only_when_it_changed(tmp_path):
    remote, repo = tmp_path / "r.git", tmp_path / "w"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    for k, v in (("user.name", "t"), ("user.email", "t@example.com"), ("commit.gpgsign", "false")):
        git(repo, "config", k, v)
    d = repo / "data/matches/m"
    d.mkdir(parents=True)
    (repo / "models").mkdir()
    (d / "corrections.json").write_text(json.dumps([{"frame": 1}]))
    (repo / "models/action_model.json").write_text("{}")
    (repo / "code.py").write_text("a = 1")
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "start"); git(repo, "remote", "add", "origin", str(remote)); git(repo, "push", "-qu", "origin", "main")
    rep = {"model_accuracy": .5, "rules_accuracy": .4, "real_touches": 3, "active": True}
    assert save_training(rep, repo) == {"state": "off"}
    git(repo, "config", "sideout.autopush", "true")
    assert save_training(rep, repo) == {"state": "unchanged"}
    (d / "corrections.json").write_text(json.dumps([{"frame": 1}, {"frame": 9}, {"frame": 20}]))
    (repo / "code.py").write_text("a = 2")                            # work in progress: must not be committed
    assert save_training(rep, repo) == {"state": "pushed"}
    assert git(remote, "log", "-1", "--format=%s", "main") == "Train: 3 corrections (+2), learned model 50% vs rules 40%"
    assert git(repo, "status", "--porcelain") == "M code.py"
    assert save_training(rep, repo) == {"state": "unchanged"}

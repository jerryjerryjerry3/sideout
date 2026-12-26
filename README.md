# SIDEOUT: AI volleyball match analyzer

Raw match video in, play-by-play out: tracked ball and players,
rally breakdowns, player profiles, a stat sheet, heatmaps, rally summaries and a
scouting report. Every AI output carries a confidence; anything under 50% is
flagged and can be corrected in the UI, which recomputes the stats.

**Status:** all 10 phases have a working first version. Accuracy against hand
labels has **not** been measured yet, because no labels exist. The Label page
creates them, and `sideout eval` scores the AI against them. See
[REPORT.md](REPORT.md) for results, runtimes and limitations.

| Phase | What | State |
|---|---|---|
| 1 | Setup, video loading, court homography (auto + manual) | ✅ solid (conf 0.95, 4.7 px drift) |
| 2 | Player detection, pose, tracking, teams | ✅ works; ID fragmentation remains |
| 3 | Ball tracking, smoothing, 3D arcs, trail overlay | ⚠️ works, low recall: the bottleneck |
| 4 | Rally segmentation, clip export, score OCR | ✅ OCR good; rally windows good |
| 5 | Contacts + action classification | ⚠️ rule-based v1, limited by ball recall |
| 6 | Stat sheet + heatmaps, edit → recompute | ✅ logic unit-tested |
| 7 | Rally summaries + scouting report | ✅ template default; Claude opt-in |
| 8 | Web UI (studded "brick" style) | ✅ |
| 9 | Labeling tool + evaluation | ✅ tool ready, no labels yet |
| 10 | Upload a match from the browser (background processing) | ✅ |

## Layout

```
backend/sideout/
  court.py, court_detect.py, stage_court.py   stage 1: court model + auto calibration
  camera.py                                    3D camera from the homography
  stage_players.py                             stage 2: YOLO11-pose + ByteTrack, stitching, roles, teams
  ball_candidates.py, ball_motion.py           stage 3a: detector + motion/colour candidates
  ball_classifier.py                           stage 3b: self-supervised patch CNN (rescoring)
  ball_track.py, stage_ball.py                 stage 3c: linking, gap fill, Kalman/RTS, 3D arcs → ball.json
  score.py, stage_rallies.py                   stage 4: score rules, OCR, rally windows, clips
  stage_events.py                              stage 5: contacts + actions
  stats.py, stage_stats.py                     stage 6: stats + heatmaps
  summaries.py                                 stage 7: summaries + scouting report
  evaluate.py                                  phase 9: metrics vs labels.json
  jobs.py                                      upload queue: runs every stage in the background
  schema.py, store.py, api.py, cli.py, video.py, render.py
backend/tests/      pytest (score rules, stats, classifier rules, players, eval, court)
frontend/           React + TypeScript + Vite + Tailwind
notebooks/          finetune_ball.ipynb (Colab)
scripts/            download_sample.sh, finish_full.sh
```

## Setup

Python 3.11+ and Node 20+. Tested on macOS with an Apple M4 (PyTorch MPS).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e backend
npm --prefix frontend install
```

Model weights (`models/`) come from the Ultralytics releases:
`yolo11s-pose.pt` and `yolo11s.pt` (ball).

## Process a match

```bash
./scripts/download_sample.sh
S=.venv/bin/sideout
$S process data/raw/usa_bulgaria_2026.mp4 --id usa_bul_2026 --title "USA vs Bulgaria" --team-a USA --team-b Bulgaria
$S players usa_bul_2026            # GPU: pose + tracking (≈ 22 fps alone on the M4)
$S ball-candidates usa_bul_2026    # GPU: detector pass for the ball
$S ball usa_bul_2026               # motion candidates, patch CNN, tracking → ball.json
$S rallies usa_bul_2026            # rally windows, scoreboard OCR, clips/
$S events usa_bul_2026             # contacts + actions (+ stats)
$S stats usa_bul_2026              # recompute stats + heatmaps
$S summarize usa_bul_2026          # template summaries; add --llm for Claude (billed)
```

For `--llm`, sign in with `ant auth login` or set `ANTHROPIC_API_KEY`. It
uses `claude-opus-5-5` and sees only the structured JSON (events, scores,
stats), with instructions to invent nothing and hedge on low-confidence events.

## Explore

```bash
.venv/bin/sideout serve                 # API on :8000
npm --prefix frontend run dev           # UI on :5173 (proxies /api, incl. websocket)
```

- **Match view:** video with toggleable overlays (studded player boxes and ID
  tags, chunky skeleton, block ball trail with confidence, court lines, brick
  action labels with confidence), a rally
  timeline coloured by point winner, and a rally panel with score, summary and
  play-by-play. Use prev/next/play, download the clip, and correct any event
  or the point winner.
- **Stats:** team cards, by-rotation side-out/point-scoring, and a player table, per set.
- **Heatmaps:** serve/attack landing, contact positions and digs as stacked
  studded bricks, filtered by team, set, rotation and player.
- **Report:** the scouting report.
- **Label** (per match): click the ball, press `N` for no ball and `1`–`8` for
  contacts, then **Score the AI**.
- **Calibrate** (per match): drag the court keypoints or click 4 of them.
- **Players** tab inside each match: a card per player, click for the full stat line and every touch (▶ jumps to it).
- **Upload match**: pick a video and name the teams. It's queued and processed in the background, one match at a
  time (about 3 min per video-minute on an M4); the home page shows progress and the match appears when done.
  Videos that aren't H.264 MP4 are re-encoded first so every browser can play them. Progress survives a server
  restart. Log: `data/matches/<id>/pipeline.log`.
- **How it works**.

## match.json

`match`, `views` (homographies), `shots` (between hard cuts, with which team
is on which side), `rallies[]` (score, serving team, rotation, winner and its
source, end reason, events with confidence and flags, summary, clip),
`stats` (match, per set, scouting report), `heatmaps`, and `processing`
(per-stage metrics and runtimes). Per-frame data lives in side files the UI
loads lazily: `tracks/chunk_XXXXX.json` (players with pose) and `ball.json`.

## Court coordinates

Metres, top-down: `x` 0→9 left→right as seen from the camera, `y` 0→18 from
the far end line to the near end line. Net at `y = 9`, 3 m lines at 6 and 12.

## Training

- **Pose:** pretrained YOLO11-pose; no training needed.
- **Ball:** a per-match patch CNN is trained automatically from pseudo-labels
  (`ball_patch_cnn.pt`, about 20 s on the M4). For a bigger gain, fine-tune the
  detector in Colab with `notebooks/finetune_ball.ipynb` on hand clicks plus
  pseudo-labels, then run `sideout ball-candidates MATCH --model models/ball_ft.pt --ball-class 0`.
- **Actions (serve / pass / set / hit …):** learns from you. See *Teaching the AI actions* below.

### Teaching the AI actions

Open **Train AI** in the menu and pick a match. It goes rally by rally: **Previous rally**, **Pause / Continue**,
**Next rally**, frame steps and slow motion. The video stops when the rally ends.

1. **Fix the list.** ✓ confirms a touch, the dropdowns change what it was or whose, ✕ removes it.
2. **Add a missed touch.** Pause on it, click the player who touched the ball, pick the action (or press 1-9).
   Pick DEAD BALL where the rally ended; nothing after it counts. Each change re-reads the rest of that rally.
3. **✓ List is right** confirms every touch still on the list and goes to the next rally. Only press it when it's true.
4. **↻ Retrain** takes seconds. The learned model takes over only when it names real touches better than the built-in
   rules on rallies it never trained on, by more than luck. Dead balls are scored separately.

### How touches are found

`contacts.py`: the ball reaches a player's arms, head or body and its path changes by more than gravity explains,
including across short gaps where the touch itself hides the ball. Everything before the server lets go of the ball is
dropped. `sequence.py` then names the whole rally at once from how each touch looks (where on the body, where the ball
goes next, distance to the net) and what usually follows what, allowing for missed touches.

After changing the tracker or the score code, `sideout retrack M`, `sideout rescore M` and `sideout events M` redo
those steps from saved data without another video pass.

Your corrections survive a re-run of `sideout events`: they're re-applied by frame.
Hand-marked contacts from the Label page count as teaching too. Keep a few labelled
rallies you never correct in the match view if you want an honest test set
(`sideout eval`).

## Tests

```bash
cd backend && ../.venv/bin/pytest -q      # 31 tests
```

## Training history on GitHub

Each **Retrain** that changed something commits the corrections and the trained model and pushes them
(`gitsync.py`). Turn it on in a clone with `git config sideout.autopush true`. Videos, match data and
YOLO weights are never committed.

## Public site (Vercel)

https://sideout-eta.vercel.app is a read-only build: browsing only, with video from YouTube's embedded player and
no analysis, teaching or uploads. To publish new results or teaching:

```bash
.venv/bin/python scripts/export_site.py
cd hosted && vercel deploy --prod
```

Only matches listed in `YOUTUBE` in `scripts/export_site.py` are published, once they finish analyzing.
Run queued analyses outside the web server with `sideout worker`.

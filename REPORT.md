# SIDEOUT: overnight report (Phases 2–10)

Sample: *USA vs Bulgaria* (public YouTube upload), 47.8 min, 1280×720, 30 fps,
fixed end-line camera, edited (hard cuts between rallies, no replays),
scoreboard overlay. Hardware: Apple M4 (MPS), no NVIDIA GPU.

**Ground truth: none.** Nothing has been hand-labelled yet, so no number
below is "accuracy vs labels". They are internal checks (consistency,
agreement between independent signals, pseudo-label validation) plus visual
spot checks. The Label page and `sideout eval` produce real metrics once ~10
rallies are labelled.

## Dev segment (first 3 min, 14 rally windows): all stages end to end

| Stage | Result | How it was checked |
|---|---|---|
| Court | conf 0.95, 4.7 px max corner drift over 4 slices | stability re-detection; net height via the 3D camera |
| Players | median 10–11 players/frame, team agrees with court side 96.2% (>1 m from net), >6 players on one team in 8.7% of frames | consistency checks |
| Player IDs | ≈1.8 tracklets per player per rally | proxy count |
| Ball | in-play coverage 43% of frames (35% observed, rest gap-filled); 32 of 162 flight segments got a 3D arc | pseudo-label validation P 0.77 / R 0.95; visual crops 13/16 correct on a test rally (was 5/16 before the patch CNN; the 3 misses were neon-green shoes, now vetoed by a colour check) |
| Score OCR | 15/15 rally boundaries read and rule-consistent; 11 winners + 3 "no point" windows | every OCR string checked by eye against the overlay: all correct |
| Serving team | from OCR (previous winner) | far-end-line visual rule agreed only 6 of 10: not reliable, OCR is used |
| Contacts | 185 candidates, 78 attributed to a player, 42 events | — |
| Actions | 13 serves, 6 passes, 3 sets, 3 attacks, 4 digs, 4 free balls, 9 overpasses; **25 of 42 flagged** (<50%) | the overpass count is a known symptom of missed contacts |
| Stats / heatmaps | computed; edit → recompute verified in the UI | 31 unit tests incl. stats/score rules |
| Summaries | template, 14 rallies | — |

**Bottom line:** court, players, score/rally structure and the stat
machinery are in good shape. The event layer (who touched it, what action)
is not trustworthy yet. Too many ball frames are missing, so contacts are
missed, and a missed set/pass makes the next touch look like an
"overpass". The fastest fix is hand labels plus the detector fine-tune (see
"Next steps").

## Full match

Full sample video (47.8 min, 86,100 frames), processed overnight. No hand labels, so these are consistency checks.

| Stage | Result | Runtime | s per video-min |
|---|---|---|---|
| Court | 1 camera view, max corner drift 4.7 px | 48 s | 1.0 |
| Players (YOLO11s-pose + ByteTrack) | 235 camera shots, median 10 players/frame, 819 referee/official tracks removed | 7,749 s | 162 |
| Ball candidates (detector / motion) | 601,848 / 1,709,170 candidates | 6,742 s / 835 s | 141 / 17 |
| Ball tracking | ball in 26,512 frames (30.8% of all frames, including dead time and replays); 521 of 2,223 segments got 3D arcs; patch CNN P 0.88 / R 0.97 vs pseudo-labels | 284 s | 6 |
| Rallies + score | 203 rallies; 204/204 scoreboard states valid; 191 winners from OCR, 12 windows with no point; median rally 11.3 s | 234 s | 5 |
| Contacts + actions | 666 events from 2,657 candidates; **431 flagged low-confidence (65%)**; serve 193, reception 95, set 62, attack 124, dig 71, freeball 64, overpass 57, **block 0** | — | — |
| Stats + template summaries | 203 rally summaries, scouting report | — | — |

The three detection passes ran at the same time and competed for the GPU, so their runtimes are higher than a solo run would take. Total wall clock was about 2.3 h, roughly 170 s per video-minute.

The video ends partway through set 4. The last scoreboard reading is sets 1–2, 18–24.

Problems found on the full match:
- **Team identity isn't certain.** The vote linking jersey colour to scoreboard team was 113 vs 77. That's below my decisive threshold, so the mapping was left as is (A = USA). Check one serve in the UI. If the colours are backwards, run `sideout teams --swap usa_bul_2026`, then `sideout events usa_bul_2026`.
- **No blocks were detected.** Block contacts at the net are lost among players' arms. The current rules only call a block when the ball reverses at the net with arms up, and that never fired.
- **Aces (22 / 20) are far too high, and hitting % is low.** Both come from missed receptions: when the reception touch isn't seen, the serve looks unreturned. These stats are not usable until the ball detector is fine-tuned on hand labels.
- Point winners and the serving team (from the scoreboard), side-out %, rally segmentation and clips are the reliable parts on the full match.

UI check: `/matches/usa_bul_2026` loads, with overlays and the overhead court working. Clips are served.

## Runtime (M4, per video-minute)

| Stage | Alone | Note |
|---|---|---|
| Court | 1.0 s | CPU |
| Players (yolo11s-pose, 1280 px) | 81 s (≈22 fps) | GPU (MPS) |
| Ball candidates (yolo11s, 1280 px) | ≈ 60–90 s (estimate) | GPU; full match ran at ~10 fps *while sharing the GPU with players* |
| Ball motion candidates | ≈ 18 s | CPU, ~100 fps |
| Ball patch CNN + tracking | ≈ 29 s (dev) | train ~20 s once per match |
| Rallies + OCR + clips | ≈ 11 s | EasyOCR on CPU |
| Events, stats, summaries | < 1 s | |
| **Total** | **≈ 3–3.5 min per video-minute** | a T4 on Colab should be ~2× faster on the GPU stages |

Live mode: yolo11n-pose + the ball detector every 2nd frame. Measured at only
about 1 fps here, because the full-match jobs were holding the GPU; expect
15–25 fps on an idle M4 at 960 px (not measured).

## Decisions I made without asking (easy to change)

1. **Per-frame data in side files** (`tracks/chunk_*.json`, `ball.json`), not
   inline in match.json (inline would be ~300 MB for this match).
2. **yolo11s-pose** as the default (same on-court recall as m, 2.7× faster).
3. **Serving team and winners come from scoreboard OCR**, because the visual
   server rule is too weak. Without a scoreboard, winners are inferred from
   the last touch (marked "inferred" and striped on the timeline).
4. **Team A = the first colour cluster seen on the far side**; the
   scoreboard-vs-colour vote only swaps teams when it's decisive (it wasn't on
   the dev segment: 6 vs 4).
5. **Rotation** numbers are relative to each set's starting rotation (true
   rotation needs the lineup).
6. **LLM summaries are opt-in** (`--llm`, Claude `claude-opus-5-5`); the
   default is a free, deterministic template. No API calls were made overnight.
7. **The event label "VNL 2026 (men)"** was my guess from the overlay. Please confirm.
8. **UI style:** studded toy-brick look (blocky panels, studded buttons and
   court, brick action labels, block player tokens and ball trail), inspired
   by building-block games but with no third-party names, logos or assets.

## Held for your approval (not done)

- Creating the GitHub repo and pushing (the nav "Source" link is disabled until then).
- Any paid API call (`summarize --llm`).
- Downloading more videos or the Ibrahim et al. dataset.

## Known limitations

- **Ball recall** (~40% of in-play frames) drives most downstream errors.
  Fast spikes blur into streaks; the ball against the crowd/ad boards is
  hard; overhead balls leave the frame top.
- **Action rules** have no notion of "ball crossed the net" except via
  the touching player's side, so missed touches become overpasses.
- **Blocks are rarely detected**: the blocker's hands and the ball overlap
  the attacker in this view.
- **Player IDs fragment** (~1.8 per player per rally); no jersey-number OCR,
  so player stats are per track ID, not per person.
- **Landing spots** for heatmaps use the next touch's position (no bounce detection yet).
- **End-line camera only**, no replays tested, no lens-distortion correction.
- The court line-width bias (2–4 px) from Phase 1 remains.

## Next steps (highest value first)

1. Label ~10 rallies on the Label page (ball every 5 frames plus all contacts,
   ~15 min per rally). That gives the first real accuracy numbers.
2. Run `notebooks/finetune_ball.ipynb` on Colab with those labels plus
   pseudo-labels, then re-run from `ball-candidates`.
3. Replace the action rules with a small temporal model trained on UI
   corrections plus labels (pose + ball window around each contact).
4. Jersey-number OCR to merge track IDs into real players.

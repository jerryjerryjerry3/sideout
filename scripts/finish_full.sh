#!/usr/bin/env bash
# Chain the post-detection stages for a match once the GPU passes have finished.
# Usage: scripts/finish_full.sh MATCH_ID
set -euo pipefail
M=${1:?match id}
D="data/matches/$M"
S=.venv/bin/sideout
echo "[finish] waiting for detection passes…"
while pgrep -f "sideout players $M" >/dev/null || pgrep -f "run_ballcand.py $M" >/dev/null || pgrep -f "ball_motion" >/dev/null; do sleep 60; done
for f in players_raw.npz ball_candidates.npz ball_motion.npz tracks.json; do
  [ -f "$D/$f" ] || { echo "[finish] missing $D/$f"; exit 1; }
done
t0=$(date +%s)
$S ball "$M"
$S rallies "$M"
$S events "$M"
$S stats "$M"
$S summarize "$M"
echo "[finish] post-detection stages took $(( $(date +%s) - t0 ))s"

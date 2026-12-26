#!/usr/bin/env bash
# Downloads the Phase-1 sample match (720p H.264 + AAC audio, ~400 MB) into data/raw/.
# Source: public YouTube upload "Volleyball USA - Bulgaria Amazing FULL Match 2026".
set -euo pipefail
cd "$(dirname "$0")/.."
FFMPEG="$(.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
mkdir -p data/raw
.venv/bin/yt-dlp --no-playlist -f "136+140" --ffmpeg-location "$FFMPEG" \
  -o "data/raw/usa_bulgaria_2026.%(ext)s" "https://www.youtube.com/watch?v=Z7u7G6x9al8"

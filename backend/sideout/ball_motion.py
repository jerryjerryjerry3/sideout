"""Stage 3a': motion + colour ball candidates (CPU, no model).

Complements the COCO detector, which misses the ball against the court and in
motion blur. A pixel is a candidate if it

* changed versus both the frame 2 before and 2 after (3-frame difference:
  only things moving *now*, not the trail they left), and
* has the match ball's colour (HSV range measured from the footage; the
  default is the yellow panels of a yellow/blue indoor ball).

Blobs are kept if ball-sized; elongated blobs are allowed because a fast ball
is a streak, not a disc. Output rows use the same layout as
ball_candidates.npz: (frame, cx, cy, w, h, conf), with a fixed
conf (`MOTION_CONF`) so the tracker can weigh the two sources.
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

MOTION_CONF = 0.12
DEFAULT_HSV_LO = (19, 70, 115)
DEFAULT_HSV_HI = (32, 255, 255)


def motion_candidates(video_path: str, out_dir: Path, start: int = 0, end: int | None = None,
                      hsv_lo=DEFAULT_HSV_LO, hsv_hi=DEFAULT_HSV_HI, diff_thr: int = 14,
                      min_area: int = 8, max_area: int = 700, ignore_top: int = 0,
                      log=print) -> Path:
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n if end is None else min(end, n)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    win: deque = deque(maxlen=5)    # (frame_idx, bgr, grey)
    rows, t0 = [], time.time()
    k3 = np.ones((3, 3), np.uint8)
    for fi in range(start, end):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        win.append((fi, f, g))
        if len(win) < 5:
            continue
        ci, cf, cg = win[2]
        pg, ng = win[0][2], win[4][2]
        mot = cv2.bitwise_and(cv2.threshold(cv2.absdiff(cg, pg), diff_thr, 255, cv2.THRESH_BINARY)[1],
                              cv2.threshold(cv2.absdiff(cg, ng), diff_thr, 255, cv2.THRESH_BINARY)[1])
        col = cv2.inRange(cv2.cvtColor(cf, cv2.COLOR_BGR2HSV), hsv_lo, hsv_hi)
        m = cv2.dilate(mot, k3) & col
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
        if ignore_top:
            m[:ignore_top] = 0
        nlab, lab, st, cen = cv2.connectedComponentsWithStats(m)
        for k in range(1, nlab):
            x, y, w, h, a = st[k]
            if not (min_area <= a <= max_area) or max(w, h) > 45 or min(w, h) < 3:
                continue
            fill = a / float(w * h)
            if fill < 0.25:                  # scattered pixels, not a ball/streak
                continue
            rows.append([ci, cen[k, 0], cen[k, 1], w, h, MOTION_CONF])
        if (fi - start) % 9000 == 0 and fi > start:
            fps = (fi - start) / (time.time() - t0)
            log(f"  motion frame {fi}/{end}  {fps:.0f} fps")
    out = out_dir / "ball_motion.npz"
    np.savez_compressed(out, rows=np.array(rows, np.float32).reshape(-1, 6), start=start, end=end)
    log(f"  motion candidates: {len(rows)} in {time.time() - t0:.0f}s")
    return out

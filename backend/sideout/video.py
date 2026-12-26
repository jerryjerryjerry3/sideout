"""Video loading helpers (thin wrapper around OpenCV's VideoCapture)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0

    def to_dict(self) -> dict:
        return {"path": self.path, "fps": self.fps, "frame_count": self.frame_count,
                "width": self.width, "height": self.height,
                "duration_s": round(self.duration_s, 3)}


class Video:
    """Random-access + sequential frame reader.

    Seeking with CAP_PROP_POS_FRAMES on H.264 decodes from the previous keyframe,
    which is slow but exact; for dense passes use `iter_frames` instead.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {self.path}")
        self.info = VideoInfo(
            path=self.path,
            fps=float(self.cap.get(cv2.CAP_PROP_FPS)) or 30.0,
            frame_count=int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        if not 20 <= self.info.fps <= 120:
            raise ValueError(f"unsupported fps {self.info.fps}")

    def frame(self, index: int) -> np.ndarray:
        index = int(np.clip(index, 0, self.info.frame_count - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, img = self.cap.read()
        if not ok:
            raise IndexError(f"could not read frame {index}")
        return img

    def frame_at(self, t_s: float) -> np.ndarray:
        return self.frame(round(t_s * self.info.fps))

    def sample(self, every_s: float, start_s: float = 0.0,
               end_s: float | None = None) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (frame_index, frame) every `every_s` seconds (sparse seeks)."""
        end_s = self.info.duration_s if end_s is None else min(end_s, self.info.duration_s)
        t = start_s
        while t < end_s - 1e-6:
            idx = round(t * self.info.fps)
            try:
                yield idx, self.frame(idx)
            except IndexError:
                return
            t += every_s

    def iter_frames(self, start: int = 0, end: int | None = None,
                    step: int = 1) -> Iterator[tuple[int, np.ndarray]]:
        """Sequential decode (fast); yields every `step`-th frame."""
        end = self.info.frame_count if end is None else end
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        i = start
        while i < end:
            ok, img = self.cap.read()
            if not ok:
                return
            if (i - start) % step == 0:
                yield i, img
            i += 1

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def match_id_for(path: str | Path) -> str:
    """Stable id: file stem + short hash of (name, size)."""
    p = Path(path)
    h = hashlib.sha1(f"{p.name}:{p.stat().st_size}".encode()).hexdigest()[:6]
    stem = "".join(c if c.isalnum() else "_" for c in p.stem.lower()).strip("_")
    return f"{stem}_{h}"

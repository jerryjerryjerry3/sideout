"""Match package on disk:  data/matches/<match_id>/match.json  (+ images, clips)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .court import homography_from_points
from .schema import HomographyModel, MatchFile

ROOT = Path(os.environ.get("SIDEOUT_DATA", Path(__file__).resolve().parents[2] / "data" / "matches"))


def match_dir(match_id: str) -> Path:
    return ROOT / match_id


def load(match_id: str) -> MatchFile:
    return MatchFile.model_validate_json((match_dir(match_id) / "match.json").read_text())


def save(m: MatchFile) -> Path:
    d = match_dir(m.match.id)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "match.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(m.model_dump_json(indent=1))
    tmp.replace(p)  # atomic: a crash never leaves a half-written match.json
    return p


def list_ids() -> list[str]:
    if not ROOT.exists():
        return []
    return sorted(p.parent.name for p in ROOT.glob("*/match.json"))


def apply_manual_calibration(match_id: str, view_id: int,
                             image_points: dict[str, list[float]]) -> MatchFile:
    """Replace a view's homography with one fitted from user-clicked keypoints."""
    m = load(match_id)
    view = next(v for v in m.views if v.id == view_id)
    h = homography_from_points({k: tuple(v) for k, v in image_points.items()}, source="manual")
    view.homography = HomographyModel(**h.to_dict())
    view.needs_review = False
    save(m)
    # re-render previews so the CLI/debug images match the UI
    import cv2
    from .render import draw_court_overlay, warp_topdown
    d = match_dir(match_id)
    bg = cv2.imread(str(d / view.background_path))
    if bg is not None:
        cv2.imwrite(str(d / f"view{view_id}_overlay.jpg"), draw_court_overlay(bg, h, f"view {view_id} manual"))
        cv2.imwrite(str(d / f"view{view_id}_topdown.jpg"), warp_topdown(bg, h))
    return m


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1))

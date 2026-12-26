"""`match.json` schema (pydantic v2).

The full shape for all phases is declared now so the frontend can be typed
against it from day one; fields filled by later phases default to empty.
Bump SCHEMA_VERSION on any breaking change.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "0.1"

Team = Literal["A", "B"]
Action = Literal["serve", "reception", "set", "attack", "block", "dig", "freeball", "overpass",
                 "dead"]   # dead = not a touch: the ball is down/out here, the rally is over


class HomographyModel(BaseModel):
    H: list[list[float]]                      # image px → court metres (3x3)
    image_points: dict[str, list[float]] = {}  # keypoint name → [x, y] px
    source: Literal["auto", "manual"] = "auto"
    confidence: float = 0.0
    reprojection_error_px: float = 0.0


class CameraView(BaseModel):
    """One static camera framing (the end-line cam may shift between sets)."""
    id: int
    homography: Optional[HomographyModel] = None
    line_scores: dict[str, float] = {}
    sample_frame: int                         # representative frame index
    background_path: str                      # player-free median image
    n_samples: int = 0
    needs_review: bool = False                # low confidence → ask for manual calibration


class ViewSegment(BaseModel):
    """Frames [start, end) shown from `view_id`; None = replay / close-up / graphics."""
    start: int
    end: int
    view_id: Optional[int] = None


class TeamInfo(BaseModel):
    id: Team
    name: str
    color: Optional[str] = None               # hex, filled by team clustering (Phase 2)


class MatchInfo(BaseModel):
    id: str
    title: str = ""
    event: str = ""
    date: Optional[str] = None
    teams: list[TeamInfo] = []
    video_path: str
    fps: float
    frame_count: int
    width: int
    height: int
    source_kind: Literal["ai_vision", "ground_truth"] = "ai_vision"


class PlayerObs(BaseModel):
    track_id: int
    team: Optional[Team] = None
    jersey: Optional[int] = None
    bbox: list[float]                          # x1,y1,x2,y2 px
    image_xy: list[float]                      # foot point, px
    court_xy: Optional[list[float]] = None     # metres
    confidence: float = 0.0


class BallObs(BaseModel):
    image_xy: Optional[list[float]] = None
    court_xy: Optional[list[float]] = None     # estimated ground position
    confidence: float = 0.0
    visible: bool = False
    interpolated: bool = False


class FrameRecord(BaseModel):
    frame: int
    ball: Optional[BallObs] = None
    players: list[PlayerObs] = []


class Event(BaseModel):
    frame: int
    side: Optional[Literal["far", "near"]] = None
    out_speed_kmh: Optional[float] = None
    out_vz: Optional[float] = None
    player_track: Optional[int] = None
    jersey: Optional[int] = None
    team: Optional[Team] = None
    action: Action
    subtype: Optional[str] = None              # e.g. spike/tip/roll, cross/line
    confidence: float
    court_xy: Optional[list[float]] = None
    rating: Optional[int] = None               # reception 0-3
    landing_xy: Optional[list[float]] = None   # where a serve/attack landed (court m)
    n_blockers: Optional[int] = None
    flagged: bool = False                      # low confidence → manual review
    edited: bool = False
    added: bool = False                        # put there by hand; the AI hadn't found it
    rule_action: Optional[str] = None          # what the hand-written rules said
    model: Optional[str] = None                # "rules" | "learned"
    features: Optional[list[float]] = None     # input to the learned action model


class Rally(BaseModel):
    id: int
    set_number: Optional[int] = None
    start_frame: int
    end_frame: int
    shot: Optional[int] = None
    serve_frame: Optional[int] = None
    last_ball_frame: Optional[int] = None
    clip_path: Optional[str] = None
    serving_team: Optional[Team] = None
    server_side: Optional[Literal["far", "near"]] = None
    rotation: Optional[int] = None                    # serving team's rotation (1-6)
    rotation_overlay: Optional[list[int]] = None      # [A, B] as read from the TV overlay
    score_before: Optional[list[int]] = None          # points [A, B]
    score_after: Optional[list[int]] = None
    sets_before: Optional[list[int]] = None
    sets_after: Optional[list[int]] = None
    winner: Optional[Team] = None
    reviewed: bool = False                     # you checked every touch on the Train page
    scored: bool = True                               # False: score unchanged (replay / re-serve)
    winner_source: Optional[Literal["ocr", "inferred", "manual"]] = None
    end_reason: Optional[str] = None
    end_court_xy: Optional[list[float]] = None
    rotations: Optional[dict[str, int]] = None        # {"A": 1-6, "B": 1-6} relative to set start
    events: list[Event] = []
    summary: Optional[str] = None
    confidence: float = 0.0


class Shot(BaseModel):
    """Continuous footage between two hard cuts (edited uploads cut between rallies)."""
    id: int
    start: int
    end: int
    far_team: Optional[Team] = None
    near_team: Optional[Team] = None


class MatchFile(BaseModel):
    schema_version: str = SCHEMA_VERSION
    match: MatchInfo
    views: list[CameraView] = []
    view_segments: list[ViewSegment] = []
    shots: list[Shot] = []
    # Per-frame data is large (≈1 MB per 10 s with pose), so it lives in
    # side files the UI loads lazily, not inline:
    #   tracks/chunk_XXXXX.json  players per frame (chunked)   [Phase 2]
    #   ball.json                ball per frame                [Phase 3]
    files: dict[str, str] = Field(default_factory=dict)
    frames: list[FrameRecord] = []             # optional inline copy (small exports only)
    rallies: list[Rally] = []
    stats: dict = Field(default_factory=dict)
    heatmaps: dict = Field(default_factory=dict)
    processing: dict = Field(default_factory=dict)  # stage → {runtime_s, version, ...}

    def view_for_frame(self, frame: int) -> Optional[CameraView]:
        for s in self.view_segments:
            if s.start <= frame < s.end:
                return next((v for v in self.views if v.id == s.view_id), None)
        return None

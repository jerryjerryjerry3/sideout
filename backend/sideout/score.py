"""Volleyball score logic: parsing OCR text and enforcing the rules.

A *state* is (sets_a, sets_b, pts_a, pts_b). Valid moves after one rally:

* one team's points +1, or
* that point ends the set (≥25, or ≥15 in the deciding 5th set, with a
  2-point lead): sets +1 and points reset to 0-0.

`reconcile` turns a noisy sequence of OCR readings (one per rally, taken
before each rally) into a rule-consistent timeline. Each reading is accepted
only if reachable from the previous accepted state in exactly the number of
rallies between them; otherwise it's discarded as a misread.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

State = tuple[int, int, int, int]   # sets_a, sets_b, pts_a, pts_b


def set_target(sets_a: int, sets_b: int, best_of: int = 5) -> int:
    return 15 if sets_a + sets_b == best_of - 1 else 25


def set_over(pa: int, pb: int, target: int) -> bool:
    return max(pa, pb) >= target and abs(pa - pb) >= 2


def apply_point(s: State, winner: str, best_of: int = 5) -> State:
    """State after `winner` ('A' or 'B') wins one rally."""
    sa, sb, pa, pb = s
    if winner == "A":
        pa += 1
    else:
        pb += 1
    if set_over(pa, pb, set_target(sa, sb, best_of)):
        return (sa + 1, sb, 0, 0) if pa > pb else (sa, sb + 1, 0, 0)
    return (sa, sb, pa, pb)


def point_winner(before: State, after: State, best_of: int = 5) -> Optional[str]:
    """Which team won the rally between two consecutive states (None if invalid)."""
    for w in ("A", "B"):
        if apply_point(before, w, best_of) == after:
            return w
    return None


def reachable(a: State, b: State, n_points: int, best_of: int = 5, allow_fewer: bool = False) -> bool:
    """Can `b` follow `a` after exactly n_points rallies (or at most n_points
    when allow_fewer: some rally windows score nothing: replays, re-serves)?"""
    frontier = {a}
    for _ in range(n_points):
        nxt = {apply_point(s, w, best_of) for s in frontier for w in "AB"}
        frontier = (frontier | nxt) if allow_fewer else nxt
        if len(frontier) > 5000:
            return True       # too far apart to check; don't reject
    return b in frontier


def is_valid_state(s: State, best_of: int = 5) -> bool:
    sa, sb, pa, pb = s
    need = best_of // 2 + 1
    if not (0 <= sa < need + 1 and 0 <= sb < need + 1) or (sa >= need and sb >= need):
        return False
    if pa < 0 or pb < 0 or pa > 60 or pb > 60:
        return False
    t = set_target(sa, sb, best_of)
    # an in-progress set can't already be won
    return not set_over(pa, pb, t) or (sa >= need or sb >= need)


_SCORE_RE = re.compile(r"\(?\s*(\d)\s*\)?\s*(\d{1,2})\s*[-–]\s*(\d{1,2})\s*\(?\s*(\d)\s*\)?")
_ROT_RE = re.compile(r"\b[Z2]([1-6])\b")


_DIGITS_RE = re.compile(r"\(\s*(\d)\s*\)?\s*(\d{1,2})\s*[-_ ]\s*(\d{1,2})\s*\(\s*(\d)\s*\)?")


def parse_score_digits(text: str) -> Optional[State]:
    """'(1 ) 18-16 (0)' from a digits-only read of the middle of the overlay."""
    m = _DIGITS_RE.search(text)
    if not m:
        return None
    sa, pa, pb, sb = (int(g) for g in m.groups())
    return (sa, sb, pa, pb) if is_valid_state((sa, sb, pa, pb)) else None


def parse_scoreboard(text: str) -> tuple[Optional[State], Optional[tuple[int, int]]]:
    """Parse 'USA Z6 (0) 02-02 (0) Z3 Bul'-style overlays.
    Returns (state, (rotation_a, rotation_b) or None)."""
    t = text.replace("O", "0").replace("o", "0").replace("|", "1")
    m = _SCORE_RE.search(t)
    state = None
    if m:
        sa, pa, pb, sb = (int(g) for g in m.groups())
        cand = (sa, sb, pa, pb)
        state = cand if is_valid_state(cand) else None
    rot = None
    if m:
        left, right = t[:m.start()], t[m.end():]
        ra, rb = _ROT_RE.findall(left), _ROT_RE.findall(right)
        if ra and rb:
            rot = (int(ra[-1]), int(rb[0]))
    return state, rot


@dataclass
class Reading:
    index: int                 # rally index this reading was taken *before*
    state: Optional[State]
    confidence: float


def reconcile(readings: list[Reading], n_rallies: int, start: State = (0, 0, 0, 0),
              best_of: int = 5) -> list[Optional[State]]:
    """States before each rally (len n_rallies + 1: the last is the final
    score). Readings not reachable from the last accepted state are rejected.
    Gaps between accepted readings are left None unless they span exactly one
    rally (then both endpoints are known)."""
    out: list[Optional[State]] = [None] * (n_rallies + 1)
    out[0] = start
    last_i, last_s = 0, start
    for r in sorted(readings, key=lambda r: r.index):
        if r.state is None or r.index <= last_i and r.index != 0:
            continue
        if r.index == 0:
            if is_valid_state(r.state, best_of):
                out[0] = last_s = r.state
            continue
        steps = r.index - last_i
        if reachable(last_s, r.state, steps, best_of, allow_fewer=True):
            out[r.index] = r.state
            last_i, last_s = r.index, r.state
    return out


NO_POINT = "-"   # window where the score did not change (replay, re-serve, timeout)


def winners_from_states(states: list[Optional[State]], best_of: int = 5) -> list[Optional[str]]:
    """Rally winners where consecutive states are known; NO_POINT if unchanged."""
    w = []
    for i in range(len(states) - 1):
        a, b = states[i], states[i + 1]
        if a and b and a == b:
            w.append(NO_POINT)
        else:
            w.append(point_winner(a, b, best_of) if a and b else None)
    return w


def fill_states(states: list[Optional[State]], winners: list[Optional[str]],
                best_of: int = 5) -> tuple[list[Optional[State]], list[Optional[str]]]:
    """Forward-fill unknown states using known/inferred winners."""
    states = list(states)
    winners = list(winners)
    for i in range(len(winners)):
        if states[i] is not None and winners[i] is not None and states[i + 1] is None:
            states[i + 1] = apply_point(states[i], winners[i], best_of)
        elif states[i] is not None and states[i + 1] is not None and winners[i] is None:
            winners[i] = point_winner(states[i], states[i + 1], best_of)
    return states, winners


def servers(winners: list[Optional[str]], first_server: Optional[str]) -> list[Optional[str]]:
    """Serving team per rally: the winner of the previous rally serves next."""
    out, cur = [], first_server
    for w in winners:
        out.append(cur)
        if w != NO_POINT:
            cur = w if w is not None else None
    return out


def rotations(winners: list[Optional[str]], servers_: list[Optional[str]],
              start: tuple[int, int] = (1, 1)) -> list[tuple[int, int]]:
    """Rotation index (1–6) per team before each rally. A team rotates when it
    wins the serve back (side-out)."""
    ra, rb = start
    out = []
    for w, s in zip(winners, servers_):
        out.append((ra, rb))
        if w not in (None, NO_POINT) and s is not None and w != s:
            if w == "A":
                ra = ra % 6 + 1
            else:
                rb = rb % 6 + 1
    return out

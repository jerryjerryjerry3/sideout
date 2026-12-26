"""Recompute stats + heatmaps from match.rallies (after any stage or edit)."""
from __future__ import annotations

from . import stats as ST


def recompute(m) -> None:
    rallies = [r.model_dump() for r in m.rallies]
    ST.add_rotations(rallies)
    for r, d in zip(m.rallies, rallies):
        r.rotations, r.rotation = d["rotations"], d["rotation"]
    sets = sorted({r["set_number"] for r in rallies if r.get("set_number")})
    m.stats = {"match": ST.compute(rallies),
               "by_set": {str(s): ST.compute(rallies, filt={"set": s}) for s in sets}}
    m.heatmaps = ST.heatmaps(rallies)
    n_ev = sum(len(r["events"]) for r in rallies)
    m.processing["stats"] = {"rallies": len(rallies), "events": n_ev,
                             "flagged": sum(e["flagged"] for r in rallies for e in r["events"]),
                             "edited": sum(e["edited"] for r in rallies for e in r["events"])}

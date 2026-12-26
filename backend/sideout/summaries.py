"""Stage 7: rally summaries + scouting report.

Two writers, both fed ONLY the structured data (events, scores, stats):
* `template` (default, free, deterministic): rule-based sentences.
* `llm` (opt-in, `--llm`): Claude via the Anthropic SDK. Costs money per run,
  so it is never on by default. Credentials: `ant auth login` or
  ANTHROPIC_API_KEY. The prompt forbids inventing anything not in the JSON
  and asks it to hedge on low-confidence events.
"""
from __future__ import annotations

import json
from typing import Optional

MODEL = "claude-opus-5-5"
NAMES = {"serve": "serve", "reception": "pass", "set": "set", "attack": "attack", "block": "block",
         "dig": "dig", "freeball": "free ball", "overpass": "overpass"}


from .stats import live  # noqa: E402


def _team(t: Optional[str], teams: dict) -> str:
    return teams.get(t, f"Team {t}") if t else "unknown team"


def template_rally(r: dict, teams: dict) -> str:
    ev = live(r.get("events"))
    if not r.get("scored", True):
        return "No point scored in this window (replay, re-serve or stoppage)."
    w = _team(r.get("winner"), teams)
    sb, sa = r.get("score_before"), r.get("score_after")
    score = f" ({sa[0]}-{sa[1]})" if sa else ""
    if not ev:
        return f"{w} won the point{score}; the ball wasn't tracked well enough to describe the rally."
    srv = _team(ev[0].get("team"), teams)
    n_cross = sum(1 for a, b in zip(ev, ev[1:]) if a.get("team") != b.get("team"))
    reason = r.get("end_reason") or "unknown"
    last = ev[-1]
    shaky = sum(e.get("flagged", False) for e in ev)
    hedge = " (some touches are low-confidence)" if shaky >= max(1, len(ev) // 2) else ""
    parts = [f"{srv} served"]
    if len(ev) == 1:
        parts.append("and the rally ended on the serve")
    else:
        parts.append("and the ball crossed the net once" if n_cross == 0 else f"and the ball crossed the net {n_cross + 1} times")
    tail = {
        "kill": f"{_team(last.get('team'), teams)} finished it with a {last.get('subtype') or 'attack'}",
        "attack error": f"{_team(last.get('team'), teams)}'s attack went wrong",
        "ace": "it was an ace", "service error": "the serve was missed",
        "block point": f"{_team(last.get('team'), teams)} stuffed it at the net",
    }.get(reason, f"it ended on a {NAMES.get(last.get('action'), last.get('action'))}")
    src = "" if r.get("winner_source") == "ocr" else " (winner inferred, not read from the scoreboard)"
    return f"{' '.join(parts)}; {tail}. Point {w}{score}{src}{hedge}."


def template_report(stats: dict, teams: dict, rallies: list[dict]) -> str:
    t = stats["match"]["teams"]
    lines = []
    for k in "AB":
        s, o = t[k], t["B" if k == "A" else "A"]
        name = _team(k, teams)
        hp = f"{s['hitting_pct']:.3f}" if s["hitting_pct"] is not None else "n/a"
        so = f"{100 * s['sideout_pct']:.0f}%" if s["sideout_pct"] is not None else "n/a"
        ps = f"{100 * s['point_scoring_pct']:.0f}%" if s["point_scoring_pct"] is not None else "n/a"
        ra = f"{s['reception_avg']:.2f}" if s["reception_avg"] is not None else "n/a"
        lines.append(f"**{name}**: side-out {so}, point-scoring {ps}; hitting {hp} "
                     f"({s['kills']} kills / {s['attempts']} attempts, {s['attack_errors']} errors); "
                     f"{s['aces']} aces vs {s['service_errors']} service errors; pass average {ra}; "
                     f"{s['digs']} digs, {s['total_blocks']:g} blocks.")
        rots = s.get("by_rotation", {})
        weak = [(ro, v["sideout_pct"]) for ro, v in rots.items() if v["received"] >= 3 and v["sideout_pct"] is not None]
        if weak:
            ro, p = min(weak, key=lambda x: x[1])
            lines.append(f"  - Weakest receive rotation: R{ro} (side-out {100 * p:.0f}%). Serve aggressively there.")
        if s["service_errors"] > s["aces"] + 2:
            lines.append("  - Gives away free points on serve; keep the ball in play when receiving.")
    n = sum(1 for r in rallies if r.get("scored", True))
    lines.append(f"\nBased on {n} rallies. Event-level stats come from AI detection with no human review "
                 f"yet; treat them as indicative.")
    return "\n".join(lines)


def _compact_rally(r: dict) -> dict:
    keys = ("action", "subtype", "team", "player_track", "rating", "confidence", "court_xy", "out_speed_kmh")
    return {"id": r["id"], "set": r.get("set_number"), "score_before": r.get("score_before"),
            "score_after": r.get("score_after"), "serving_team": r.get("serving_team"),
            "winner": r.get("winner"), "winner_source": r.get("winner_source"), "scored": r.get("scored", True),
            "end_reason": r.get("end_reason"),
            "events": [{k: e.get(k) for k in keys if e.get(k) is not None} for e in live(r.get("events"))]}


SYSTEM = """You write volleyball play-by-play summaries and scouting notes for coaches.
Use ONLY facts present in the JSON you are given. Never invent players, names, speeds,
locations or outcomes. Events with confidence below 0.5 are uncertain: hedge ("appears to")
or leave them out. If winner_source is "inferred", say the winner is inferred.
Team keys A and B map to the names given. Players are identified only by track number."""


def _client():
    import anthropic
    return anthropic.Anthropic()


def _call(client, prompt: str, max_tokens: int = 16000) -> str:
    resp = client.messages.create(
        model=MODEL, max_tokens=max_tokens, system=SYSTEM,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": prompt}])
    if resp.stop_reason == "refusal":
        raise RuntimeError("model declined")
    return "".join(b.text for b in resp.content if b.type == "text")


def llm_rallies(rallies: list[dict], teams: dict, batch: int = 25) -> dict[int, str]:
    client = _client()
    out: dict[int, str] = {}
    for i in range(0, len(rallies), batch):
        chunk = [_compact_rally(r) for r in rallies[i:i + batch]]
        prompt = (f"Teams: {json.dumps(teams)}\nRallies:\n{json.dumps(chunk)}\n\n"
                  "For each rally write 1-2 sentences. Reply with a JSON object mapping rally id "
                  "(as a string) to the summary, and nothing else.")
        txt = _call(client, prompt).strip()
        txt = txt[txt.find("{"): txt.rfind("}") + 1]
        for k, v in json.loads(txt).items():
            out[int(k)] = str(v)
    return out


def llm_report(stats: dict, teams: dict, rallies: list[dict]) -> str:
    client = _client()
    prompt = (f"Teams: {json.dumps(teams)}\nMatch stats (computed from AI events):\n"
              f"{json.dumps(stats['match'])}\n\nRally outcomes:\n"
              f"{json.dumps([{k: r.get(k) for k in ('id', 'set_number', 'serving_team', 'winner', 'end_reason', 'rotations')} for r in rallies])}\n\n"
              "Write a scouting report (markdown, under 400 words): for each team, strengths, weaknesses, "
              "rotation tendencies and 3 tactical recommendations for an opponent. Cite the numbers you use.")
    return _call(client, prompt)


def run(m, use_llm: bool = False, log=print) -> dict:
    teams = {t.id: t.name for t in m.match.teams} if m.match.teams else {"A": "Team A", "B": "Team B"}
    rallies = [r.model_dump() for r in m.rallies]
    source = "template"
    summ = {r["id"]: template_rally(r, teams) for r in rallies}
    report = template_report(m.stats, teams, rallies)
    if use_llm:
        try:
            summ.update(llm_rallies(rallies, teams))
            report = llm_report(m.stats, teams, rallies)
            source = MODEL
        except Exception as e:   # credentials missing, network, quota: keep the template text
            log(f"  LLM unavailable ({type(e).__name__}: {e}); kept template summaries")
    for r in m.rallies:
        r.summary = summ.get(r.id)
    m.processing["summaries"] = {"source": source}
    m.stats["scouting_report"] = {"text": report, "source": source}
    log(f"  summaries: {len(summ)} rallies, source={source}")
    return {"source": source}

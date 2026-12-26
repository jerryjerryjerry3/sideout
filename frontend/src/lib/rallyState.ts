import type { BallFile, Event, MatchFile, Rally, TeamId } from './api'

export type RallyPhase =
  | { kind: 'before'; server: TeamId | null }
  | { kind: 'live'; side: TeamId | null; sure: boolean }
  | { kind: 'dead'; winner: TeamId | null; side: TeamId | null; reason: string | null; sure: boolean }

const other = (t: TeamId | null): TeamId | null => (t === 'A' ? 'B' : t === 'B' ? 'A' : null)

/** Seconds the dead-ball card stays up after the last ball contact before auto-pause. */
export const DEAD_HOLD_S = 1.5

/** Play; pausing again straight away is fine, not an error. */
export const startVideo = (v: HTMLVideoElement) => { v.play().catch(() => {}) }

/** The mark that ends the rally (same rule as stats.py `dead_event`). */
export function deadEvent(r: Rally): Event | null {
  const ds = r.events.filter((e) => e.action === 'dead' && (e.edited || e.confidence >= 0.5))
  return ds.find((e) => e.added) ?? ds[0] ?? null
}

/** Real touches only: no dead-ball marks, nothing after the ball was dead. */
export function liveEvents(r: Rally): Event[] {
  const d = deadEvent(r)
  return r.events.filter((e) => e.action !== 'dead' && (!d || e.frame <= d.frame))
}

/** The frame to auto-pause at for a rally: shortly after the ball dies, never into the next rally. */
export function stopFrame(m: MatchFile, i: number): number {
  const r = m.rallies[i]
  const mark = deadEvent(r)
  const dead = (mark?.frame ?? r.last_ball_frame ?? r.end_frame) + Math.round(DEAD_HOLD_S * m.match.fps)
  const next = m.rallies[i + 1]?.start_frame ?? Infinity
  return Math.min(mark ? dead : Math.max(dead, r.end_frame), next - 1)
}

function teamOnSide(m: MatchFile, r: Rally, side: 'far' | 'near'): TeamId | null {
  const shot = m.shots.find((s) => s.id === r.shot)
  return (side === 'far' ? shot?.far_team : shot?.near_team) ?? null
}

/** Ball side from the 3D track, only where the ball has a fitted height (otherwise the
 *  ground projection of a ball in the air is meaningless). */
function ballSide(m: MatchFile, r: Rally, ball: BallFile | null, f: number): TeamId | null {
  for (let d = 0; d <= 3; d++) {
    const b = ball?.frames[String(f - d)]
    if (b && b[5] != null && b[6] != null) return teamOnSide(m, r, b[5] < 9 ? 'far' : 'near')
  }
  return null
}

/** What's happening at frame f of rally r: before the serve, in play (and on whose
 *  side), or dead (whose point, where the ball went down). */
export function rallyPhase(m: MatchFile, r: Rally, ball: BallFile | null, f: number): RallyPhase {
  const evs = liveEvents(r)
  const serveF = r.serve_frame ?? evs[0]?.frame ?? r.start_frame
  if (f < serveF) return { kind: 'before', server: r.serving_team ?? null }
  const mark = deadEvent(r)
  const lastBall = mark?.frame ?? r.last_ball_frame ?? r.end_frame
  if (mark ? f >= lastBall : f > lastBall) {
    // where did it die? measured ball position first, then the way the rally ended
    let side = ballSide(m, r, ball, lastBall)
    let sure = side != null
    const last = evs[evs.length - 1]
    if (side == null && r.winner) {
      const reason = r.end_reason ?? ''
      if (/kill|ace|landed in|block point/.test(reason)) side = other(r.winner)      // put down on the loser's floor
      else if (/error|out/.test(reason) && last?.team) side = last.team === r.winner ? other(r.winner) : last.team
      sure = false
    }
    return { kind: 'dead', winner: r.scored === false ? null : r.winner ?? null, side, reason: r.end_reason ?? null, sure }
  }
  const measured = ballSide(m, r, ball, f)
  if (measured) return { kind: 'live', side: measured, sure: true }
  // between two touches: the ball is on the toucher's side until halfway to the next touch
  const prev = [...evs].reverse().find((e) => e.frame <= f)
  const next = evs.find((e) => e.frame > f)
  if (!prev) return { kind: 'live', side: r.serving_team ?? null, sure: false }
  if (!next || next.team === prev.team) return { kind: 'live', side: next ? prev.team : other(prev.team) ?? prev.team, sure: false }
  return { kind: 'live', side: f < (prev.frame + next.frame) / 2 ? prev.team : next.team, sure: false }
}

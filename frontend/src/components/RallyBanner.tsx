import type { MatchFile, TeamId } from '../lib/api'
import { teamHex, teamName } from '../lib/matchData'
import type { RallyPhase } from '../lib/rallyState'

/** Studded status bar over the video: who's serving, whose side the ball is on, and when the
 *  ball is dead: whose point and where it went down. A "?" means inferred, not measured. */
export default function RallyBanner({ match, phase }: { match: MatchFile; phase: RallyPhase }) {
  const chip = (t: TeamId | null, text: string) => (
    <span className="tag text-white" style={{ background: t ? teamHex(t) : '#64748b' }}>{text}</span>
  )
  const name = (t: TeamId | null) => (t ? teamName(match, t) : '?')

  if (phase.kind === 'dead') {
    return (
      <div className="pointer-events-none absolute inset-x-0 top-3 flex justify-center">
        <div className="brick-flat flex flex-wrap items-center justify-center gap-2 px-4 py-2" style={{ ['--brick' as string]: '#1d2433' }}>
          <span className="tag bg-brick-yellow text-brick-ink">⬤ DEAD BALL</span>
          {phase.winner ? chip(phase.winner, `POINT ${name(phase.winner)}`) : chip(null, 'NO POINT')}
          {phase.side && chip(phase.side, `DOWN ON ${name(phase.side)} SIDE${phase.sure ? '' : ' ?'}`)}
          {phase.reason && <span className="tag bg-white text-brick-ink">{phase.reason.toUpperCase()}</span>}
        </div>
      </div>
    )
  }
  return (
    <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap items-center gap-2">
      {phase.kind === 'before'
        ? <>
            <span className="tag bg-white text-brick-ink">BEFORE SERVE</span>
            {phase.server && chip(phase.server, `${name(phase.server)} SERVING`)}
          </>
        : <>
            <span className="tag bg-brick-green text-white">▶ IN PLAY</span>
            {phase.side && chip(phase.side, `BALL ON ${name(phase.side)} SIDE${phase.sure ? '' : ' ?'}`)}
          </>}
    </div>
  )
}

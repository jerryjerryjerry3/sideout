import type { Event, MatchFile, Rally, TeamId } from '../lib/api'
import { ACTION_COLOR, ACTION_LABEL, clock, teamColor, teamName } from '../lib/matchData'
import { deadEvent } from '../lib/rallyState'

export const ACTIONS: Event['action'][] = ['serve', 'reception', 'set', 'attack', 'block', 'dig', 'freeball', 'overpass', 'dead']

const select = 'rounded-md border-2 border-black/20 bg-white px-1 text-xs font-bold text-brick-ink'

/** The touches of one rally. With `onEdit`, each can be confirmed, corrected or removed. */
export default function TouchList({ match, rally, frame, onSeek, onEdit }: {
  match: MatchFile; rally: Rally; frame: number; onSeek: (frame: number) => void
  onEdit?: (idx: number, patch: Partial<Event> & { delete?: boolean }) => void
}) {
  const dead = deadEvent(rally)
  if (rally.events.length === 0) return <p className="font-semibold opacity-70">No touches found in this rally (the ball wasn't tracked well enough).</p>
  return (
    <ol className="space-y-2">
      {rally.events.map((e, i) => {
        const after = !!dead && e !== dead && e.frame > dead.frame
        return (
          <li key={`${e.frame}-${e.action === 'dead'}`} className={`flex flex-wrap items-center gap-2 rounded-lg border-2 border-black/10 p-2 ${Math.abs(frame - e.frame) < 10 ? 'bg-brick-yellow/40' : ''} ${after ? 'opacity-50' : ''}`}>
            <button className="tag text-white" style={{ background: e.flagged ? '#64748b' : ACTION_COLOR[e.action] }} onClick={() => onSeek(e.frame)}>
              {ACTION_LABEL[e.action]}{e.subtype ? ` · ${e.subtype}` : ''}
            </button>
            {e.action === 'dead' ? <span className="text-sm font-bold">rally over at {clock(e.frame / match.match.fps)}</span> : <>
              <span className="inline-block h-3 w-3 rounded-sm" style={{ background: teamColor(match, e.team) }} />
              <span className="text-sm font-bold">{teamName(match, e.team)}{e.player_track != null && ` #${e.player_track % 10000}`}</span>
            </>}
            {after && <span className="tag bg-white text-brick-ink">after dead ball: not counted</span>}
            {e.rating != null && e.action === 'reception' && <span className="tag bg-white text-brick-ink">pass {e.rating}</span>}
            {e.out_speed_kmh != null && e.action !== 'dead' && <span className="tag bg-white text-brick-ink">{Math.round(e.out_speed_kmh)} km/h</span>}
            {!e.edited && <span className={`tag ${e.confidence < 0.5 ? 'bg-team-b text-white' : 'bg-brick-green text-white'}`}>{Math.round(e.confidence * 100)}%</span>}
            {e.edited ? <span className="tag bg-brick-sky text-white">{e.added && e.action !== 'dead' ? 'ADDED' : 'TAUGHT'}</span>
              : e.model === 'learned' && <span className="tag bg-accent text-white">LEARNED</span>}
            {onEdit && <>
              <select aria-label="Action" className={`ml-auto ${select}`} value={e.action} onChange={(ev) => onEdit(i, { action: ev.target.value as Event['action'] })}>
                {ACTIONS.map((a) => <option key={a} value={a}>{ACTION_LABEL[a]}</option>)}
              </select>
              {e.action !== 'dead' && <select aria-label="Team" className={select} value={e.team ?? ''} onChange={(ev) => onEdit(i, { team: ev.target.value as TeamId })}>
                {!e.team && <option value="">team?</option>}
                <option value="A">{teamName(match, 'A')}</option><option value="B">{teamName(match, 'B')}</option>
              </select>}
              {!e.edited && <button className="btn btn-green !px-2 !py-0 !text-xs" title="This is right: teach the AI" onClick={() => onEdit(i, { action: e.action })}>✓</button>}
              <button className="btn btn-ghost !px-2 !py-0 !text-xs" title="Not a touch: remove" onClick={() => onEdit(i, { delete: true })}>✕</button>
            </>}
          </li>
        )
      })}
    </ol>
  )
}

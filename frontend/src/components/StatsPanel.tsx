import { useState } from 'react'
import type { MatchFile, StatLine, TeamId } from '../lib/api'
import { fmt3, pct, teamColor, teamName } from '../lib/matchData'

const COLS: [keyof StatLine, string, (v: never) => string][] = [
  ['kills', 'K', String], ['attack_errors', 'E', String], ['attempts', 'TA', String], ['hitting_pct', 'HIT%', fmt3 as never],
  ['aces', 'SA', String], ['service_errors', 'SE', String], ['reception_avg', 'PASS', ((v: number | null) => (v == null ? '–' : v.toFixed(2))) as never],
  ['digs', 'DIG', String], ['block_solos', 'BS', String], ['block_assists', 'BA', String], ['set_assists', 'AST', String], ['points', 'PTS', String],
]

export default function StatsPanel({ match }: { match: MatchFile }) {
  const sets = Object.keys(match.stats.by_set ?? {})
  const [set, setSet] = useState('all')
  const st = set === 'all' ? match.stats.match : match.stats.by_set?.[set]
  if (!st) return <p className="font-bold">No stats yet: run <code>sideout stats</code>.</p>
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap gap-2">
        {['all', ...sets].map((s) => (
          <button key={s} className={`btn ${set === s ? 'btn-blue' : 'btn-ghost'}`} data-on={set === s} onClick={() => setSet(s)}>{s === 'all' ? 'Match' : `Set ${s}`}</button>
        ))}
      </div>
      <div className="grid gap-5 md:grid-cols-2">
        {(['A', 'B'] as TeamId[]).map((t) => {
          const s = st.teams[t]
          return (
            <div key={t} className="brick-flat p-5" style={{ ['--brick' as string]: t === 'A' ? '#d8e6ff' : '#ffd9d7' }}>
              <h3 className="title-block text-2xl text-brick-ink" style={{ color: teamColor(match, t) }}>{teamName(match, t)}</h3>
              <div className="mt-3 grid grid-cols-3 gap-3 text-brick-ink">
                {[['Side-out', pct(s.sideout_pct)], ['Point-scoring', pct(s.point_scoring_pct)], ['Hitting', fmt3(s.hitting_pct)],
                  ['Kills', s.kills], ['Aces', s.aces], ['Blocks', s.total_blocks]].map(([k, v]) => (
                  <div key={k as string} className="brick p-2 text-center" style={{ ['--brick' as string]: '#ffffff' }}>
                    <div className="text-2xl font-black">{v}</div><div className="eyebrow">{k}</div>
                  </div>
                ))}
              </div>
              <p className="eyebrow mt-4 text-brick-ink">By rotation (relative to set start)</p>
              <table className="mt-1 w-full text-sm font-bold text-brick-ink">
                <thead><tr className="text-left opacity-70"><th>Rot</th><th>Recv</th><th>Side-out</th><th>Served</th><th>Pt-scoring</th></tr></thead>
                <tbody>
                  {Object.entries(s.by_rotation ?? {}).map(([r, v]) => (
                    <tr key={r}><td>R{r}</td><td>{v.received}</td><td>{pct(v.sideout_pct)}</td><td>{v.served}</td><td>{pct(v.point_scoring_pct)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        })}
      </div>
      <div className="brick-flat overflow-x-auto p-5">
        <p className="eyebrow mb-2">Players (tracked IDs; jersey numbers need OCR or the labeling tool)</p>
        <table className="w-full text-sm font-bold">
          <thead><tr className="text-left opacity-70"><th>Player</th>{COLS.map(([, l]) => <th key={l} className="px-2">{l}</th>)}</tr></thead>
          <tbody>
            {Object.entries(st.players).sort((a, b) => b[1].points - a[1].points || b[1].attempts - a[1].attempts).map(([pid, s]) => (
              <tr key={pid} className="border-t-2 border-black/5">
                <td className="py-1"><span className="mr-2 inline-block h-3 w-3 rounded-sm" style={{ background: teamColor(match, s.team ?? null) }} />#{Number(pid) % 10000}</td>
                {COLS.map(([k, l, f]) => <td key={l} className="px-2">{f(s[k] as never)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-xs font-semibold opacity-60">All numbers come from AI-detected events (including low-confidence ones). Correct events in the rally panel to fix them.</p>
      </div>
    </div>
  )
}

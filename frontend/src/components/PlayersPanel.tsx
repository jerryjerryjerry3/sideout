import { useMemo, useState } from 'react'
import type { Event, MatchFile, StatLine, TeamId } from '../lib/api'
import { liveEvents } from '../lib/rallyState'
import { ACTION_COLOR, ACTION_LABEL, clock, fmt3, pct, teamHex, teamName } from '../lib/matchData'

type Sort = 'points' | 'kills' | 'digs' | 'touches'

/** Player profiles for one match: cards, then a detail view with every touch. */
export default function PlayersPanel({ match, onWatch }: { match: MatchFile; onWatch: (frame: number) => void }) {
  const [team, setTeam] = useState<TeamId | 'all'>('all')
  const [sort, setSort] = useState<Sort>('points')
  const [open, setOpen] = useState<string | null>(null)

  const touches = useMemo(() => {
    const by: Record<string, { e: Event; rally: number }[]> = {}
    for (const r of match.rallies) for (const e of liveEvents(r)) {
      if (e.player_track == null) continue
      ;(by[String(e.player_track)] ??= []).push({ e, rally: r.id })
    }
    return by
  }, [match])

  const rows = Object.entries(match.stats.match?.players ?? {})
    .filter(([, s]) => team === 'all' || s.team === team)
    .sort(([a, x], [b, y]) => sort === 'touches'
      ? (touches[b]?.length ?? 0) - (touches[a]?.length ?? 0)
      : (y[sort] as number) - (x[sort] as number) || y.attempts - x.attempts)

  const sel = open ? match.stats.match?.players[open] : undefined
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        {(['all', 'A', 'B'] as const).map((t) => (
          <button key={t} className={`btn !py-1 !text-xs ${team === t ? (t === 'B' ? 'btn-red' : 'btn-blue') : 'btn-ghost'}`} data-on={team === t}
            onClick={() => setTeam(t)}>{t === 'all' ? 'Both teams' : teamName(match, t)}</button>
        ))}
        <span className="ml-4 text-sm font-black">Sort:</span>
        {(['points', 'kills', 'digs', 'touches'] as Sort[]).map((s) => (
          <button key={s} className={`btn !py-1 !text-xs ${sort === s ? 'btn-green' : 'btn-ghost'}`} data-on={sort === s} onClick={() => setSort(s)}>{s}</button>
        ))}
      </div>
      <p className="mt-3 max-w-3xl text-sm font-semibold opacity-70">
        Players are tracker IDs within this match. Jersey numbers aren't read yet, so one person can show up under a few IDs
        when tracking breaks. Click a card for the full line and every touch.
      </p>

      {sel && open && (
        <div className="brick-flat mt-5 p-5" style={{ ['--brick' as string]: sel.team === 'B' ? '#ffd9d7' : '#d8e6ff' }}>
          <div className="flex items-center gap-3 text-brick-ink">
            <Badge pid={open} team={sel.team} size={56} />
            <div>
              <div className="text-2xl font-black">Player #{Number(open) % 10000}</div>
              <div className="eyebrow">{teamName(match, sel.team ?? null)} · {match.match.title}</div>
            </div>
            <button className="btn btn-ghost ml-auto !py-1 !text-xs" onClick={() => setOpen(null)}>✕ Close</button>
          </div>
          <StatGrid s={sel} />
          <h3 className="mt-5 font-black text-brick-ink">Touches ({touches[open]?.length ?? 0})</h3>
          <div className="mt-2 flex flex-wrap gap-2">
            {(touches[open] ?? []).map(({ e, rally }, i) => (
              <button key={i} className="tag text-white" style={{ background: e.flagged ? '#64748b' : ACTION_COLOR[e.action] }}
                title={`Rally ${rally + 1} · ${Math.round(e.confidence * 100)}% sure`} onClick={() => onWatch(e.frame)}>
                ▶ {ACTION_LABEL[e.action]} · R{rally + 1} · {clock(e.frame / match.match.fps)}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {rows.map(([pid, s]) => (
          <button key={pid} onClick={() => setOpen(pid)} className="brick-flat block p-4 text-left transition-transform hover:-translate-y-1"
            style={{ ['--brick' as string]: s.team === 'B' ? '#ffd9d7' : '#d8e6ff' }}>
            <div className="flex items-center gap-3 text-brick-ink">
              <Badge pid={pid} team={s.team} />
              <div>
                <div className="text-lg font-black">#{Number(pid) % 10000}</div>
                <div className="eyebrow">{teamName(match, s.team ?? null)} · {touches[pid]?.length ?? 0} touches</div>
              </div>
            </div>
            <div className="mt-3 grid grid-cols-4 gap-1 text-center text-brick-ink">
              {[['PTS', s.points], ['K', s.kills], ['HIT', fmt3(s.hitting_pct)], ['DIG', s.digs]].map(([k, v]) => (
                <div key={k as string} className="rounded-md border-2 border-black/15 bg-white py-1"><div className="font-black">{v}</div><div className="text-[10px] font-black opacity-60">{k}</div></div>
              ))}
            </div>
          </button>
        ))}
      </div>
      {rows.length === 0 && <p className="mt-6 font-bold opacity-70">No player stats for this match yet.</p>}
    </div>
  )
}

function Badge({ pid, team, size = 40 }: { pid: string; team?: TeamId | null; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" aria-hidden>
      <rect x="4" y="8" width="32" height="30" rx="6" fill="black" opacity=".3" />
      <rect x="4" y="5" width="32" height="30" rx="6" fill={teamHex(team ?? null)} />
      <circle cx="20" cy="12" r="6" fill="rgba(255,255,255,.5)" />
      <text x="20" y="31" textAnchor="middle" fontSize="12" fontWeight="900" fill="white">{Number(pid) % 10000}</text>
    </svg>
  )
}

function StatGrid({ s }: { s: StatLine }) {
  const cells: [string, string | number][] = [
    ['Points', s.points], ['Kills', s.kills], ['Attack errors', s.attack_errors], ['Attempts', s.attempts],
    ['Hitting %', fmt3(s.hitting_pct)], ['Aces', s.aces], ['Service errors', s.service_errors], ['Serves', s.serves],
    ['Receptions', s.receptions], ['Pass avg (0–3)', s.reception_avg != null ? s.reception_avg.toFixed(2) : '—'],
    ['Digs', s.digs], ['Blocks', s.total_blocks], ['Set assists', s.set_assists],
    ['Reception errors', s.reception_errors], ['Side-out %', pct(s.sideout_pct ?? null)],
  ]
  return (
    <div className="mt-4 grid grid-cols-3 gap-2 text-center text-brick-ink sm:grid-cols-5">
      {cells.map(([k, v]) => (
        <div key={k} className="rounded-md border-2 border-black/15 bg-white py-2">
          <div className="text-xl font-black">{v}</div><div className="text-[10px] font-black uppercase opacity-60">{k}</div>
        </div>
      ))}
    </div>
  )
}

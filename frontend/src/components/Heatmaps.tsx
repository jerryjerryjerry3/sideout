import { useMemo, useState } from 'react'
import type { HeatPoint, MatchFile, TeamId } from '../lib/api'
import OverheadCourt from './OverheadCourt'
import { teamName } from '../lib/matchData'

type Kind = 'serve_landing' | 'attack_landing' | 'positions' | 'digs'
const KIND_LABEL: Record<Kind, string> = { serve_landing: 'Serve landing', attack_landing: 'Attack landing', positions: 'Contact positions', digs: 'Digs' }

/** Heatmap as a grid of studded bricks (1 m cells), stacked taller where denser. */
export default function Heatmaps({ match }: { match: MatchFile }) {
  const [kind, setKind] = useState<Kind>('positions')
  const [team, setTeam] = useState<TeamId | 'all'>('all')
  const [set, setSet] = useState<number | 'all'>('all')
  const [rot, setRot] = useState<number | 'all'>('all')
  const [player, setPlayer] = useState<number | 'all'>('all')

  const all: HeatPoint[] = match.heatmaps?.[kind] ?? []
  const sets = [...new Set(match.rallies.map((r) => r.set_number).filter(Boolean))] as number[]
  const playersList = [...new Set(all.filter((p) => team === 'all' || p.team === team).map((p) => p.player).filter((p): p is number => p != null))]
  const pts = all.filter((p) => (team === 'all' || p.team === team) && (set === 'all' || p.set === set) &&
    (rot === 'all' || p.rotation === rot) && (player === 'all' || p.player === player))

  const cells = useMemo(() => {
    const m = new Map<string, number>()
    for (const p of pts) {
      const k = `${Math.floor(p.x)},${Math.floor(p.y)}`
      m.set(k, (m.get(k) ?? 0) + 1)
    }
    return m
  }, [pts])
  const max = Math.max(1, ...cells.values())

  const sel = 'rounded-md border-2 border-black/20 bg-white px-2 py-1 text-sm font-bold text-brick-ink'
  return (
    <div className="grid gap-5 lg:grid-cols-[1fr_360px]">
      <div className="space-y-4">
        <div className="flex flex-wrap gap-2">
          {(Object.keys(KIND_LABEL) as Kind[]).map((k) => (
            <button key={k} className={`btn ${kind === k ? 'btn-blue' : 'btn-ghost'}`} data-on={kind === k} onClick={() => setKind(k)}>{KIND_LABEL[k]}</button>
          ))}
        </div>
        <div className="brick-flat flex flex-wrap gap-3 p-4">
          <label className="font-bold">Team <select className={sel} value={team} onChange={(e) => { setTeam(e.target.value as TeamId | 'all'); setPlayer('all') }}>
            <option value="all">Both</option><option value="A">{teamName(match, 'A')}</option><option value="B">{teamName(match, 'B')}</option></select></label>
          <label className="font-bold">Set <select className={sel} value={set} onChange={(e) => setSet(e.target.value === 'all' ? 'all' : Number(e.target.value))}>
            <option value="all">All</option>{sets.map((s) => <option key={s} value={s}>{s}</option>)}</select></label>
          <label className="font-bold">Rotation <select className={sel} value={rot} onChange={(e) => setRot(e.target.value === 'all' ? 'all' : Number(e.target.value))}>
            <option value="all">All</option>{[1, 2, 3, 4, 5, 6].map((r) => <option key={r} value={r}>R{r}</option>)}</select></label>
          <label className="font-bold">Player <select className={sel} value={player} onChange={(e) => setPlayer(e.target.value === 'all' ? 'all' : Number(e.target.value))}>
            <option value="all">All</option>{playersList.map((p) => <option key={p} value={p}>#{p % 10000}</option>)}</select></label>
        </div>
        <p className="font-bold">{pts.length} points{pts.length < 10 ? ' (too few for a reliable pattern)' : ''}. Landing spots come from where the next touch happened, so they're approximate.</p>
      </div>
      <div className="brick-flat p-3" style={{ ['--brick' as string]: '#39a7ff' }}>
        <OverheadCourt className="w-full">
          {[...cells.entries()].map(([k, n]) => {
            const [cx, cy] = k.split(',').map(Number)
            const t = n / max
            const lift = 0.06 + 0.22 * t
            const col = `hsl(${50 - 50 * t} 100% ${60 - 15 * t}%)`
            return (
              <g key={k} opacity={0.35 + 0.65 * t}>
                <rect x={cx + 0.06} y={cy + 0.06 + lift} width={0.88} height={0.88} rx={0.12} fill="black" opacity={0.35} />
                <rect x={cx + 0.06} y={cy + 0.06} width={0.88} height={0.88} rx={0.12} fill={col} stroke="rgba(0,0,0,.4)" strokeWidth={0.04} />
                <circle cx={cx + 0.5} cy={cy + 0.5} r={0.26} fill={col} stroke="rgba(255,255,255,.6)" strokeWidth={0.04} />
                <text x={cx + 0.5} y={cy + 0.62} textAnchor="middle" fontSize={0.32} fontWeight={900} fill="#1d2433">{n}</text>
              </g>
            )
          })}
        </OverheadCourt>
      </div>
    </div>
  )
}

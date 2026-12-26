import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type BallFile, type MatchFile, type PlayerRow, type TeamId, type TrackChunk } from './api'

export const CHUNK = 300
export const SKELETON: [number, number][] = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6]]

export const ACTION_LABEL: Record<string, string> = {
  serve: 'SERVE', reception: 'PASS', set: 'SET', attack: 'ATTACK', block: 'BLOCK', dig: 'DIG', freeball: 'FREE BALL', overpass: 'OVERPASS', dead: 'DEAD BALL',
}
export const ACTION_COLOR: Record<string, string> = {
  serve: '#39a7ff', reception: '#2fbf4a', set: '#ffcc00', attack: '#e5322d', block: '#8b5cf6', dig: '#14b8a6', freeball: '#94a3b8', overpass: '#f97316', dead: '#111827',
}

export function teamColor(_m: MatchFile | null, t: TeamId | null | undefined): string {
  if (!t) return '#8a8f99'
  return t === 'A' ? 'var(--color-team-a)' : 'var(--color-team-b)'
}
/** Concrete colour for canvas (CSS variables don't resolve there). */
export function teamHex(t: TeamId | null | undefined): string {
  return t === 'A' ? '#1f6feb' : t === 'B' ? '#e5322d' : '#8a8f99'
}
export function teamName(m: MatchFile | null, t: TeamId | null | undefined): string {
  return m?.match.teams.find((x) => x.id === t)?.name ?? (t ? `Team ${t}` : '?')
}

/** Match + ball + lazily cached player chunks. */
export function useMatchData(id: string) {
  const [match, setMatch] = useState<MatchFile | null>(null)
  const [ball, setBall] = useState<BallFile | null>(null)
  const [error, setError] = useState('')
  const chunks = useRef(new Map<number, Record<string, PlayerRow[]> | 'loading'>())
  const [version, bump] = useState(0)

  useEffect(() => {
    api.match(id).then((m) => {
      setMatch(m)
      if (m.files.ball) api.file<BallFile>(id, m.files.ball).then(setBall).catch(() => {})
    }).catch((e) => setError(String(e)))
  }, [id])

  const players = useCallback((frame: number): PlayerRow[] => {
    const c = Math.floor(frame / CHUNK)
    const got = chunks.current.get(c)
    if (got === undefined) {
      chunks.current.set(c, 'loading')
      api.file<TrackChunk>(id, `tracks/chunk_${String(c).padStart(5, '0')}.json`)
        .then((d) => { chunks.current.set(c, d.frames); bump((x) => x + 1) })
        .catch(() => chunks.current.set(c, {}))
      // prefetch next
      return []
    }
    if (got === 'loading') return []
    if (!chunks.current.has(c + 1)) players((c + 1) * CHUNK)
    return got[String(frame)] ?? []
  }, [id])

  return { match, setMatch, ball, players, error, version }
}

export const pct = (v: number | null | undefined, d = 0) => (v == null ? '–' : `${(100 * v).toFixed(d)}%`)
export const fmt3 = (v: number | null | undefined) => (v == null ? '–' : v.toFixed(3).replace(/^0/, '').replace(/^-0/, '-'))
export const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`

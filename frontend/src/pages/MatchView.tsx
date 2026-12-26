import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api, type Event, type MatchFile, type Rally, type TeamId } from '../lib/api'
import TeachBox from '../components/TeachBox'
import TouchList from '../components/TouchList'
import VideoStage, { type Overlays } from '../components/VideoStage'
import { HOSTED } from '../lib/hosted'
import StatsPanel from '../components/StatsPanel'
import Heatmaps from '../components/Heatmaps'
import PlayersPanel from '../components/PlayersPanel'
import { liveEvents, rallyPhase, startVideo, stopFrame } from '../lib/rallyState'
import RallyBanner from '../components/RallyBanner'
import { clock, teamColor, teamName, useMatchData } from '../lib/matchData'

type Tab = 'rallies' | 'players' | 'stats' | 'heatmaps' | 'report'

export default function MatchView() {
  const { id = '' } = useParams()
  const { match, setMatch, ball, players, error } = useMatchData(id)
  const [tab, setTab] = useState<Tab>('rallies')
  const [frame, setFrame] = useState(0)
  const [sel, setSel] = useState(0)
  const [ov, setOv] = useState<Overlays>({ players: true, skeleton: false, ball: true, court: HOSTED, actions: true, status: true })
  const video = useRef<HTMLVideoElement>(null)
  const onFrame = useCallback((f: number) => setFrame(f), [])
  const [note, setNote] = useState('')
  const failed = (what: string) => (e: unknown) => setNote(`${what} didn't work: ${e instanceof Error ? e.message : e}`)

  const rallies = match?.rallies ?? []
  const rally: Rally | undefined = rallies[sel]
  const H = match?.views[0]?.homography?.H ?? null

  const seek = (f: number, play = false) => {
    const v = video.current
    if (!v || !match) return
    v.currentTime = f / match.match.fps
    if (play) startVideo(v)
    if (play && HOSTED) window.scrollTo({ top: 0, behavior: 'smooth' })
  }
  const pick = (i: number, play = false) => {
    const r = rallies[i]
    if (!r) return
    setSel(i)
    seek(r.start_frame, play)
  }
  // keep the selected rally in step with playback
  const playing = rallies.findIndex((r) => frame >= r.start_frame && frame <= r.end_frame)
  if (playing >= 0 && playing !== sel && !video.current?.paused) setSel(playing)
  // auto-pause once the selected rally's ball is dead, so it doesn't run on into the next rally
  const [autoPause, setAutoPause] = useState(true)
  const prevFrame = useRef(0)
  useEffect(() => {
    const v = video.current, prev = prevFrame.current
    prevFrame.current = frame
    if (!autoPause || !match || !rally || !v || v.paused) return
    // only when playback crosses the end, so pressing play again carries on from there
    const stop = stopFrame(match, sel)
    if (prev < stop && frame >= stop && frame - prev < match.match.fps) v.pause()
  }, [frame, autoPause, match, rally, sel])

  if (error) return <main className="mx-auto max-w-7xl p-5 font-bold text-team-b">{error}</main>
  if (!match) return <main className="mx-auto max-w-7xl p-5 font-bold">Loading…</main>

  const apply = (res: { rally: Rally; stats: MatchFile['stats']; heatmaps: MatchFile['heatmaps'] }) =>
    setMatch({ ...match, stats: res.stats, heatmaps: res.heatmaps, rallies: match.rallies.map((r) => (r.id === res.rally.id ? res.rally : r)) })
  const editEvent = (idx: number, patch: Partial<Event> & { delete?: boolean }) => rally && api.editEvent(id, rally.id, idx, { ...patch, frame: rally.events[idx].frame }).then(apply).catch(failed('Saving that change'))
  const playPause = () => { const v = video.current; if (v) { if (v.paused) startVideo(v); else v.pause() } }
  const step = (n: number) => { video.current?.pause(); seek(Math.max(0, frame + n)) }
  const nextStart = rallies[sel + 1]?.start_frame ?? match.match.frame_count
  const canMarkDead = !!rally && frame >= rally.start_frame && frame < nextStart
  const markDead = () => { if (rally && canMarkDead) { video.current?.pause(); api.addEvent(id, rally.id, { frame, action: 'dead' }).then(apply).catch(failed('Marking the dead ball')) } }
  const setWinner = (w: TeamId) => rally && api.editRally(id, rally.id, { winner: w }).then(apply).catch(failed('Saving that change'))

  const [ta, tb] = match.match.teams
  return (
    <main className="mx-auto max-w-7xl px-5 pb-16 pt-6">
      <div className="mb-4 flex flex-wrap items-end gap-4">
        <div>
          <span className="eyebrow">{match.match.event}</span>
          <h1 className="title-block flex items-center gap-3 text-3xl">
            <span style={{ color: 'var(--color-team-a)' }}>{ta?.name}</span><span className="opacity-40">vs</span>
            <span style={{ color: 'var(--color-team-b)' }}>{tb?.name}</span>
          </h1>
        </div>
        <span className="tag mb-1 bg-accent text-white">{match.match.source_kind === 'ground_truth' ? 'GROUND TRUTH' : 'AI VISION'}</span>
        <div className="ml-auto flex flex-wrap gap-2">
          {(['rallies', 'players', 'stats', 'heatmaps', 'report'] as Tab[]).map((t) => (
            <button key={t} className={`btn ${tab === t ? 'btn-blue' : 'btn-ghost'}`} data-on={tab === t} onClick={() => setTab(t)}>{t}</button>
          ))}
          {!HOSTED && <>
            <Link to={`/matches/${id}/label`} className="btn btn-ghost">Label</Link>
            <Link to={`/train/${id}`} className="btn btn-green">Train</Link>
            <Link to={`/matches/${id}/calibrate`} className="btn btn-ghost">Calibrate</Link>
          </>}
        </div>
      </div>

      <div className={tab === 'rallies' ? '' : 'hidden'}>
        <div>
          <div className="brick-flat p-3" style={{ ['--brick' as string]: '#1d2433' }}>
            <VideoStage youtubeId={match.match.youtube_id} src={api.videoUrl(id)} width={match.match.width} height={match.match.height} fps={match.match.fps}
              H={H} ball={ball} players={players} events={rally ? liveEvents(rally) : []} overlays={ov} videoRef={video} onFrame={onFrame}>
              {ov.status && rally && frame >= rally.start_frame && frame <= stopFrame(match, sel) + 5 &&
                <RallyBanner match={match} phase={rallyPhase(match, rally, ball, frame)} />}
            </VideoStage>
            {!HOSTED && (
              <div className="mt-3 flex flex-wrap items-center gap-2">
                <button className="btn btn-blue !py-1 !text-xs" onClick={playPause}>⏯ Play / pause</button>
                <button className="btn btn-ghost !py-1 !text-xs" title="Back 5 frames" onClick={() => step(-5)}>−5</button>
                <button className="btn btn-ghost !py-1 !text-xs" title="Back 1 frame" onClick={() => step(-1)}>−1</button>
                <button className="btn btn-ghost !py-1 !text-xs" title="Forward 1 frame" onClick={() => step(1)}>+1</button>
                <button className="btn btn-ghost !py-1 !text-xs" title="Forward 5 frames" onClick={() => step(5)}>+5</button>
                <button className="btn !py-1 !text-xs" disabled={!canMarkDead} onClick={markDead}
                  title="Teach the AI that the ball is dead at this exact moment">⬤ Dead ball here{rally ? ` · rally ${rally.id + 1}` : ''}</button>
              </div>
            )}
            <div className="mt-3 flex flex-wrap items-center gap-2">
              {(Object.keys(ov) as (keyof Overlays)[]).filter((k) => !HOSTED || k !== 'skeleton').map((k) => (
                <button key={k} className={`btn !py-1 !text-xs ${ov[k] ? 'btn-green' : 'btn-ghost'}`} data-on={ov[k]}
                  onClick={() => setOv({ ...ov, [k]: !ov[k] })}>{k}</button>
              ))}
              <button className={`btn !py-1 !text-xs ${autoPause ? 'btn-green' : 'btn-ghost'}`} data-on={autoPause}
                title="Stop the video when the rally ends" onClick={() => setAutoPause(!autoPause)}>⏸ pause after rally</button>
              <span className="ml-auto font-mono text-xs font-bold text-white/80">{clock(frame / match.match.fps)} · f{frame}</span>
            </div>
          </div>
        </div>

        <Timeline match={match} sel={sel} frame={frame} onPick={(i) => pick(i)} />

        {rally && (
          <div className="mt-6 grid gap-5 lg:grid-cols-[1fr_1fr]">
            <div className="brick-flat p-5">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="title-block text-2xl">Rally {rally.id + 1}</h2>
                {rally.set_number && <span className="tag bg-white text-brick-ink">SET {rally.set_number}</span>}
                {rally.score_before && <span className="tag bg-brick-yellow text-brick-ink">{rally.score_before[0]}–{rally.score_before[1]} → {rally.score_after?.[0]}–{rally.score_after?.[1]}</span>}
                {rally.serving_team && <span className="tag text-white" style={{ background: teamColor(match, rally.serving_team) }}>SERVE {teamName(match, rally.serving_team)}</span>}
                {rally.rotation && <span className="tag bg-white text-brick-ink">R{rally.rotation}</span>}
              </div>
              <p className="mt-3 font-semibold">{rally.summary ?? '—'}</p>
              <div className="mt-3 flex flex-wrap items-center gap-2 text-sm font-bold">
                <span>Point:</span>
                {rally.scored ? (
                  <>
                    {(['A', 'B'] as TeamId[]).map((t) => (
                      <button key={t} className={`btn !py-1 !text-xs ${rally.winner === t ? (t === 'A' ? 'btn-blue' : 'btn-red') : 'btn-ghost'}`}
                        data-on={rally.winner === t} disabled={HOSTED && rally.winner !== t} onClick={() => !HOSTED && setWinner(t)}>{teamName(match, t)}</button>
                    ))}
                    <span className="tag bg-white text-brick-ink">{rally.winner_source ?? 'unknown'}</span>
                    {rally.end_reason && <span className="tag bg-white text-brick-ink">{rally.end_reason}</span>}
                  </>
                ) : <span className="opacity-70">no point (replay / re-serve)</span>}
              </div>
              <div className="mt-4 flex flex-wrap gap-2">
                <button className="btn btn-ghost" onClick={() => pick(Math.max(0, sel - 1))} disabled={sel === 0}>◀ Prev</button>
                <button className="btn btn-green" onClick={() => pick(sel, true)}>▶ Play rally</button>
                <button className="btn btn-ghost" onClick={() => pick(Math.min(rallies.length - 1, sel + 1))} disabled={sel >= rallies.length - 1}>Next ▶</button>
                {rally.clip_path && <a className="btn" href={api.clipUrl(id, rally.id)} download>⬇ Clip</a>}
              </div>
            </div>
            <div className="brick-flat p-5">
              <p className="eyebrow mb-2">Play-by-play · click to jump{HOSTED ? '' : ' · edit to correct'}</p>
              <TouchList match={match} rally={rally} frame={frame} onSeek={(f) => seek(Math.max(0, f - 15))} onEdit={HOSTED ? undefined : editEvent} />
              {HOSTED ? <p className="mt-3 text-xs font-semibold opacity-60">The AI made these calls from the video. Red percentages are ones it isn't sure about.</p> : <>
              <p className="my-3 text-xs font-semibold opacity-60">✓ = right · dropdown = fix it · ✕ = not a touch. To go through a match and add missed touches, use <Link className="underline" to={`/train/${id}`}>Train</Link>.</p>
              <TeachBox onRetrained={() => api.match(id).then(setMatch)} note={note} />
              </>}
            </div>
          </div>
        )}
      </div>

      {tab === 'players' && <PlayersPanel match={match} onWatch={(f) => {
        setTab('rallies')
        const i = rallies.findIndex((r) => f >= r.start_frame && f <= r.end_frame)
        if (i >= 0) setSel(i)
        setTimeout(() => { seek(Math.max(0, f - 30), true); window.scrollTo({ top: 0, behavior: 'smooth' }) }, 50)
      }} />}
      {tab === 'stats' && <StatsPanel match={match} />}
      {tab === 'heatmaps' && <Heatmaps match={match} />}
      {tab === 'report' && (
        <div className="brick-flat p-6">
          <div className="flex items-center gap-2"><h2 className="title-block text-2xl">Scouting report</h2>
            <span className="tag bg-white text-brick-ink">{match.stats.scouting_report?.source ?? 'none'}</span></div>
          <div className="mt-4 whitespace-pre-wrap font-semibold leading-relaxed">{match.stats.scouting_report?.text ?? 'Run `sideout summarize`.'}</div>
        </div>
      )}
    </main>
  )
}

function Timeline({ match, sel, frame, onPick }: { match: MatchFile; sel: number; frame: number; onPick: (i: number) => void }) {
  const n = match.match.frame_count
  const rs = match.rallies
  const lo = rs.length ? rs[0].start_frame : 0
  const hi = rs.length ? rs[rs.length - 1].end_frame : n
  const span = Math.max(1, hi - lo)
  return (
    <div className="brick-flat mt-6 p-4">
      <div className="mb-2 flex items-center gap-3"><p className="eyebrow">Rally timeline</p>
        <span className="text-xs font-bold opacity-60">block colour = point winner · grey = no point · striped = winner inferred</span></div>
      <div className="relative h-12">
        {rs.map((r, i) => {
          const left = ((r.start_frame - lo) / span) * 100, w = Math.max(0.6, ((r.end_frame - r.start_frame) / span) * 100)
          const bg = r.scored ? (r.winner ? (r.winner === 'A' ? '#1f6feb' : '#e5322d') : '#a3a3a3') : '#cbd5e1'
          return (
            <button key={r.id} title={`Rally ${r.id + 1}${r.score_after ? ` → ${r.score_after.join('-')}` : ''}`} onClick={() => onPick(i)}
              className="absolute top-2 h-8 rounded-md border-2 transition-transform hover:-translate-y-1"
              style={{
                left: `${left}%`, width: `${w}%`, background: bg, borderColor: i === sel ? '#ffcc00' : 'rgba(0,0,0,.35)',
                boxShadow: i === sel ? '0 0 0 3px #ffcc00' : '0 3px 0 rgba(0,0,0,.3)',
                backgroundImage: r.winner_source === 'inferred' ? 'repeating-linear-gradient(45deg, transparent 0 4px, rgba(255,255,255,.4) 4px 8px)' : undefined,
              }} />
          )
        })}
        <div className="pointer-events-none absolute top-0 h-12 w-1 rounded bg-brick-ink dark:bg-white" style={{ left: `${Math.min(100, Math.max(0, ((frame - lo) / span) * 100))}%` }} />
      </div>
    </div>
  )
}

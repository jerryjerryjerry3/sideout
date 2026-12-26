import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, type EditResult, type Event, type MatchSummary, type PlayerRow } from '../lib/api'
import type { Pt } from '../lib/court'
import { ACTION_COLOR, ACTION_LABEL, clock, teamHex, teamName, useMatchData } from '../lib/matchData'
import { deadEvent, liveEvents, startVideo, stopFrame } from '../lib/rallyState'
import VideoStage, { type Overlays } from '../components/VideoStage'
import TouchList, { ACTIONS } from '../components/TouchList'
import TeachBox from '../components/TeachBox'

const OVERLAYS: Overlays = { players: false, skeleton: true, ball: true, court: false, actions: true, status: false }

/** Pick which match to train on. */
export function TrainHome() {
  const [matches, setMatches] = useState<MatchSummary[] | null>(null)
  const [error, setError] = useState('')
  useEffect(() => { api.matches().then(setMatches).catch((e) => setError(String(e))) }, [])
  return (
    <main className="mx-auto max-w-3xl px-5 py-10">
      <h1 className="title-block text-4xl">Train the AI</h1>
      <p className="mt-2 font-semibold opacity-80">Go through a match rally by rally, fix what the AI got wrong and add the touches it missed.</p>
      {error && <p className="mt-4 font-bold text-team-b">{error}</p>}
      <div className="mt-6 grid gap-4">
        {matches?.map((m) => (
          <Link key={m.id} to={`/train/${m.id}`} className="brick-flat flex flex-wrap items-center gap-3 p-5 transition-transform hover:-translate-y-1">
            <span className="text-2xl font-black">{m.teams.map((t) => t.name).join(' vs ')}</span>
            <span className="tag ml-auto bg-brick-yellow text-brick-ink">{m.reviewed} of {m.rallies} rallies done</span>
          </Link>
        ))}
        {matches?.length === 0 && <p className="font-bold opacity-70">No analyzed matches yet.</p>}
      </div>
    </main>
  )
}

/** The player you mean when you click at p: the box under the click, else the nearest one. */
function playerAt(p: Pt, rows: PlayerRow[]): PlayerRow | null {
  let best: PlayerRow | null = null, score = Infinity
  for (const r of rows) {
    const [, , x1, y1, x2, y2] = r
    const out = Math.hypot(Math.max(x1 - p[0], 0, p[0] - x2), Math.max(y1 - p[1], 0, p[1] - y2))
    const s = out * 10 + Math.hypot((x1 + x2) / 2 - p[0], (y1 + y2) / 2 - p[1])
    if (s < score) { best = r; score = s }
  }
  return best
}

/** Rally-by-rally training: play, pause, correct, add missed touches, next. */
export default function Train() {
  const { id = '' } = useParams()
  const nav = useNavigate()
  const { match, setMatch, ball, players, error } = useMatchData(id)
  const [sel, setSel] = useState<number | null>(null)
  const [frame, setFrame] = useState(0)
  const [paused, setPaused] = useState(true)
  const [speed, setSpeed] = useState(1)
  const [click, setClick] = useState<{ frame: number; xy: Pt } | null>(null)
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState('')
  const video = useRef<HTMLVideoElement>(null)
  const prevFrame = useRef(0)
  const onFrame = useCallback((f: number) => setFrame(f), [])

  const rallies = match?.rallies ?? []
  const fps = match?.match.fps ?? 30
  const rally = sel != null ? rallies[sel] : undefined
  const seek = (f: number) => { if (video.current) video.current.currentTime = f / fps }
  const go = (i: number, play = true) => {
    const r = rallies[i], v = video.current
    if (!r || !v) return
    setSel(i); setClick(null); setNote('')
    sessionStorage.setItem(`train-${id}`, String(r.id))
    seek(r.start_frame); prevFrame.current = r.start_frame
    if (play) startVideo(v); else v.pause()
  }
  // open where you left off, else at the first rally you haven't finished
  useEffect(() => {
    if (!match || sel != null || !match.rallies.length) return
    const last = match.rallies.findIndex((r) => String(r.id) === sessionStorage.getItem(`train-${id}`))
    const i = last >= 0 ? last : Math.max(0, match.rallies.findIndex((r) => !r.reviewed))
    const v = video.current
    if (!v) return
    const start = () => { setSel(i); v.currentTime = match.rallies[i].start_frame / match.match.fps }
    if (v.readyState >= 1) start()
    else { v.addEventListener('loadedmetadata', start, { once: true }); return () => v.removeEventListener('loadedmetadata', start) }
  }, [match, sel, id])
  useEffect(() => { if (video.current) video.current.playbackRate = speed }, [speed, match])
  // stop when the rally is over; Continue carries on from there
  useEffect(() => {
    const v = video.current, prev = prevFrame.current
    prevFrame.current = frame
    if (!match || sel == null || !v || v.paused) return
    const stop = stopFrame(match, sel)
    if (prev < stop && frame >= stop && frame - prev < fps) v.pause()
  }, [frame, match, sel, fps])
  useEffect(() => {
    const v = video.current
    if (!v) return
    const f = () => setPaused(v.paused)
    v.addEventListener('play', f); v.addEventListener('pause', f)
    return () => { v.removeEventListener('play', f); v.removeEventListener('pause', f) }
  }, [match])

  const save = async (what: Promise<EditResult>) => {
    setBusy(true); setNote('')
    try {
      const res = await what
      setMatch((m) => m && { ...m, stats: res.stats, heatmaps: res.heatmaps, rallies: m.rallies.map((r) => (r.id === res.rally.id ? res.rally : r)) })
      return true
    } catch (e) {
      setNote(`That wasn't saved: ${e instanceof Error ? e.message : e}`)
      return false
    } finally { setBusy(false) }
  }
  const marked = click?.frame === frame ? click.xy : null
  const here = players(frame)
  const who = marked ? playerAt(marked, here) : null
  const ballHere = ball?.frames[String(frame)]
  const inRally = !!rally && frame >= rally.start_frame && frame < (rallies[sel! + 1]?.start_frame ?? Infinity)
  const canAdd = inRally && !busy
  const add = (action: Event['action']) => {
    if (!rally || !canAdd) return
    video.current?.pause()
    if (action !== 'dead' && !marked && !ballHere) { setNote('Click the player who touched the ball first, then pick the action.'); return }
    save(api.addEvent(id, rally.id, { frame, action, ...(action !== 'dead' && marked ? { xy: marked, player_track: who?.[0] } : {}) }))
      .then((ok) => ok && setClick(null))
  }
  const edit = (i: number, patch: Partial<Event> & { delete?: boolean }) =>
    rally && !busy && save(api.editEvent(id, rally.id, i, { ...patch, frame: rally.events[i].frame }))
  const toggle = () => { const v = video.current; if (v) { if (v.paused) startVideo(v); else v.pause() } }
  const step = (n: number) => { video.current?.pause(); seek(Math.max(0, frame + n)) }
  const finish = async () => {
    if (!rally || sel == null || busy) return
    if (await save(api.confirmRally(id, rally.id)) && sel + 1 < rallies.length) go(sel + 1)
  }

  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLSelectElement || e.target instanceof HTMLInputElement || e.metaKey || e.ctrlKey || e.altKey) return
      const key = e.key.toLowerCase()
      if (key === ' ') toggle()
      else if (key === 'arrowleft') step(e.shiftKey ? -5 : -1)
      else if (key === 'arrowright') step(e.shiftKey ? 5 : 1)
      else if (key === 'n' && sel != null) go(sel + 1)
      else if (key === 'p' && sel != null) go(sel - 1)
      else if (key === 'r' && sel != null) go(sel)
      else if (key === 'enter') finish()
      else if (/^[1-9]$/.test(key)) add(ACTIONS[Number(key) - 1])
      else return
      e.preventDefault()
      if (e.target instanceof HTMLElement) e.target.blur()      // so Space and Enter don't also press a button
    }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  })

  if (error) return <main className="mx-auto max-w-7xl p-5 font-bold text-team-b">{error}</main>
  if (!match) return <main className="mx-auto max-w-7xl p-5 font-bold">Loading…</main>
  const { width, height } = match.match
  const reviewed = rallies.filter((r) => r.reviewed).length
  const end = rally && sel != null ? Math.max(stopFrame(match, sel), rally.end_frame, ...rally.events.map((e) => e.frame)) : 1
  const at = (f: number) => `${Math.min(100, Math.max(0, ((f - (rally?.start_frame ?? 0)) / Math.max(1, end - (rally?.start_frame ?? 0))) * 100))}%`
  const left = rally ? liveEvents(rally).filter((e) => !e.edited).length : 0
  return (
    <main className="mx-auto max-w-7xl px-5 pb-16 pt-6">
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <h1 className="title-block text-3xl">Train · {match.match.teams.map((t) => t.name).join(' vs ')}</h1>
        <span className="tag bg-brick-yellow text-brick-ink">{reviewed} of {rallies.length} rallies done</span>
        <button className="btn btn-ghost ml-auto !py-1 !text-xs" onClick={() => nav('/train')}>Other match</button>
        <Link to={`/matches/${id}`} className="btn btn-ghost !py-1 !text-xs">Match page</Link>
      </div>

      <div className="grid gap-5 lg:grid-cols-[1.7fr_1fr]">
        <div className="brick-flat p-3" style={{ ['--brick' as string]: '#1d2433' }}>
          <VideoStage src={api.videoUrl(id)} width={width} height={height} fps={fps} H={null} ball={ball} players={players}
            events={rally ? liveEvents(rally) : []} overlays={OVERLAYS} videoRef={video} onFrame={onFrame}>
            <div className="absolute inset-0 cursor-crosshair" title="Click the player who touched the ball"
              onClick={(e) => {
                const b = e.currentTarget.getBoundingClientRect()
                video.current?.pause(); setNote('')
                setClick({ frame, xy: [Math.round(((e.clientX - b.left) / b.width) * width), Math.round(((e.clientY - b.top) / b.height) * height)] })
              }}>
              {who && <div className="pointer-events-none absolute rounded-md border-4 border-brick-yellow"
                style={{ left: `${(who[2] / width) * 100}%`, top: `${(who[3] / height) * 100}%`, width: `${((who[4] - who[2]) / width) * 100}%`, height: `${((who[5] - who[3]) / height) * 100}%` }} />}
              {marked && <div className="pointer-events-none absolute h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-sm border-2 border-black bg-brick-yellow"
                style={{ left: `${(marked[0] / width) * 100}%`, top: `${(marked[1] / height) * 100}%` }} />}
            </div>
          </VideoStage>

          <div className="relative mt-3 h-7 cursor-pointer rounded-md bg-black/40" title="Click to jump within the rally"
            onClick={(e) => { const b = e.currentTarget.getBoundingClientRect(); if (rally) { video.current?.pause(); seek(Math.round(rally.start_frame + ((e.clientX - b.left) / b.width) * (end - rally.start_frame))) } }}>
            {rally?.events.map((e) => <span key={`${e.frame}-${e.action === 'dead'}`} className="absolute top-1 h-5 w-2.5 -translate-x-1/2 rounded-sm border-2 border-white/70"
              title={ACTION_LABEL[e.action]} style={{ left: at(e.frame), background: ACTION_COLOR[e.action] }} />)}
            <span className="pointer-events-none absolute top-0 h-7 w-1 -translate-x-1/2 bg-white" style={{ left: at(frame) }} />
          </div>

          <div className="mt-3 grid grid-cols-3 gap-3">
            <button className="btn btn-ghost" disabled={!sel} onClick={() => sel != null && go(sel - 1)}>◀ Previous rally</button>
            <button className={`btn ${paused ? 'btn-green' : 'btn-red'}`} onClick={toggle}>{paused ? '▶ Continue' : '⏸ Pause'}</button>
            <button className="btn btn-ghost" disabled={sel == null || sel + 1 >= rallies.length} onClick={() => sel != null && go(sel + 1)}>Next rally ▶</button>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button className="btn btn-ghost !py-1 !text-xs" onClick={() => sel != null && go(sel)}>↺ Replay rally</button>
            {[-5, -1, 1, 5].map((n) => <button key={n} className="btn btn-ghost !py-1 !text-xs" title={`${Math.abs(n)} frame${Math.abs(n) > 1 ? 's' : ''} ${n < 0 ? 'back' : 'forward'}`} onClick={() => step(n)}>{n > 0 ? `+${n}` : `−${-n}`}</button>)}
            <span className="ml-2 text-xs font-black text-white/80">Speed</span>
            {[0.25, 0.5, 1].map((s) => <button key={s} className={`btn !py-1 !text-xs ${speed === s ? 'btn-blue' : 'btn-ghost'}`} data-on={speed === s} onClick={() => setSpeed(s)}>{s}×</button>)}
            <span className="ml-auto font-mono text-xs font-bold text-white/80">{clock(frame / fps)} · f{frame}</span>
          </div>

          <div className="mt-4 rounded-lg border-2 border-white/15 p-3 text-white">
            <p className="font-black">+ Add a missed touch</p>
            <p className="mt-1 text-sm font-semibold opacity-80">
              {!inRally ? 'Move the video back into this rally first.'
                : who ? <>At this moment: <b style={{ color: teamHex(who[1]) === '#1f6feb' ? '#7fb0ff' : '#ff9a97' }}>{teamName(match, who[1])} #{who[0] % 10000}</b>. Now pick what they did:</>
                  : 'Pause on the touch, click the player who touched the ball, then pick what they did:'}
            </p>
            <div className="mt-2 flex flex-wrap gap-2">
              {ACTIONS.map((a, i) => (
                <button key={a} disabled={!canAdd} onClick={() => add(a)} className="tag border-2 border-white/20 text-white disabled:opacity-40" style={{ background: ACTION_COLOR[a] }}>
                  <span className="opacity-70">{i + 1}</span> {ACTION_LABEL[a]}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="space-y-5">
          <div className="brick-flat p-4">
            <div className="mb-3 flex flex-wrap items-center gap-2">
              <h2 className="title-block text-2xl">Rally {rally ? rally.id + 1 : '…'}</h2>
              {rally?.score_before && <span className="tag bg-brick-yellow text-brick-ink">{rally.score_before.join('–')} → {rally.score_after?.join('–')}</span>}
              {rally?.serving_team && <span className="tag text-white" style={{ background: teamHex(rally.serving_team) }}>SERVE {teamName(match, rally.serving_team)}</span>}
              {rally?.reviewed && <span className="tag bg-brick-green text-white">✓ DONE</span>}
            </div>
            {rally && <TouchList match={match} rally={rally} frame={frame} onSeek={(f) => { video.current?.pause(); seek(f) }} onEdit={edit} />}
            <button className="btn btn-green mt-4 w-full" disabled={!rally || busy} onClick={finish}>
              {busy ? 'Saving…' : left ? `✓ List is right: teach ${left} touch${left > 1 ? 'es' : ''}, next rally` : '✓ Done, next rally'}
            </button>
            <p className="mt-2 text-xs font-semibold opacity-60">
              Press this only when the list matches the rally. It confirms every touch still on it{rally && !deadEvent(rally) ? ', so remove the wrong ones first' : ''}.
            </p>
            {note && <p className="mt-2 text-sm font-bold text-team-b">⚠ {note}</p>}
          </div>
          <TeachBox onRetrained={() => api.match(id).then(setMatch)} />
          <p className="text-xs font-semibold opacity-60">
            Keys: <b>Space</b> pause/continue · <b>←/→</b> 1 frame (Shift: 5) · <b>N</b>/<b>P</b> next/previous rally · <b>R</b> replay · <b>1–9</b> add a touch · <b>Enter</b> done, next rally
          </p>
        </div>
      </div>
    </main>
  )
}

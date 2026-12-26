import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type MatchSummary, type UploadJob } from '../lib/api'
import { HOSTED } from '../lib/hosted'
import OverheadCourt from '../components/OverheadCourt'

export default function Home() {
  const [matches, setMatches] = useState<MatchSummary[] | null>(null)
  const [error, setError] = useState('')
  const [jobs, setJobs] = useState<UploadJob[]>([])
  useEffect(() => { api.matches().then(setMatches).catch((e) => setError(String(e))) }, [])
  useEffect(() => {
    if (HOSTED) return
    let alive = true
    let had = 0
    const poll = () => api.uploads().then((js) => {
      if (!alive) return
      if (js.length < had) api.matches().then(setMatches)   // one finished: refresh the list
      had = js.length
      setJobs(js)
    }).catch(() => {})
    poll()
    const t = setInterval(poll, 10000)
    return () => { alive = false; clearInterval(t) }
  }, [])
  const retry = (id: string) => api.retryUpload(id).then(() => api.uploads().then(setJobs))

  return (
    <main className="mx-auto max-w-7xl px-5">
      <section className="grid items-center gap-10 py-14 md:grid-cols-[1.3fr_1fr]">
        <div>
          <span className="tag bg-brick-yellow text-brick-ink">AI volleyball match analysis</span>
          <h1 className="title-block mt-5 text-6xl md:text-8xl">SIDEOUT</h1>
          <p className="mt-4 max-w-xl text-lg font-semibold opacity-80">
            Raw match video in, play-by-play out: tracked ball and players,
            rally breakdowns, player profiles and a stat sheet. Every AI call shows its confidence.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <a href="#matches" className="btn">Browse matches →</a>
            <Link to="/how-it-works" className="btn btn-blue">How it works →</Link>
            {!HOSTED && <Link to="/upload" className="btn btn-green">⬆ Upload a match</Link>}
          </div>
        </div>
        <div className="brick mx-auto w-full max-w-xs p-4" style={{ ['--brick' as string]: '#39a7ff' }}>
          <OverheadCourt className="w-full" dots={[
            { id: 1, xy: [2, 3], color: 'var(--color-team-a)', label: '1' }, { id: 2, xy: [6.5, 4], color: 'var(--color-team-a)', label: '2' },
            { id: 3, xy: [4.5, 7.5], color: 'var(--color-team-a)', label: '3' }, { id: 4, xy: [3, 14], color: 'var(--color-team-b)', label: '4' },
            { id: 5, xy: [7, 12.8], color: 'var(--color-team-b)', label: '5' }, { id: 6, xy: [4.5, 10.4], color: 'var(--color-team-b)', label: '6' },
          ]} path={[[6.5, 19.5], [5.5, 12], [4.5, 7.5], [3.5, 4]]} />
        </div>
      </section>

      <section id="matches" className="py-10">
        <h2 className="title-block mb-6 text-3xl">Matches</h2>
        {error && <p className="font-bold text-team-b">Backend not reachable: run <code>sideout serve</code>. ({error})</p>}
        <div className="grid gap-6 md:grid-cols-2">
          {jobs.map((j) => (
            <div key={j.id} className="brick-flat p-5 opacity-95">
              <div className="flex items-center justify-between">
                <span className="eyebrow">{j.event || 'Match'}</span>
                <span className={`tag text-white ${j.state === 'failed' ? 'bg-team-b' : 'bg-brick-sky'}`}>
                  {j.state === 'failed' ? 'FAILED' : j.state === 'queued' ? 'IN QUEUE' : 'ANALYZING'}
                </span>
              </div>
              <h3 className="mt-3 text-2xl font-black">{j.teams[0]} <span className="opacity-50">vs</span> {j.teams[1]}</h3>
              <div className="mt-3 h-4 overflow-hidden rounded-md border-2 border-black/20 bg-white">
                <div className="h-full bg-brick-green transition-all" style={{ width: `${Math.round(j.progress * 100)}%` }} />
              </div>
              <p className="mt-2 text-sm font-bold">
                {j.state === 'failed' ? j.error
                  : j.state === 'queued' ? 'Waiting for the match ahead of it to finish.'
                  : `${Math.round(j.progress * 100)}% · ${j.stages.find((s) => s.state === 'running')?.label ?? 'Starting'}`}
              </p>
              {j.state === 'failed' && <button className="btn btn-blue mt-3 !py-1 !text-xs" onClick={() => retry(j.id)}>↻ Try again</button>}
            </div>
          ))}
          {matches?.map((m) => (
            <Link key={m.id} to={`/matches/${m.id}`} className="brick-flat block p-5 transition-transform hover:-translate-y-1">
              <div className="flex items-center justify-between">
                <span className="eyebrow">{m.event || 'Match'}</span>
                <span className={`tag ${m.source_kind === 'ground_truth' ? 'bg-brick-green text-white' : 'bg-accent text-white'}`}>
                  {m.source_kind === 'ground_truth' ? 'GROUND TRUTH' : 'AI VISION'}
                </span>
              </div>
              <h3 className="mt-3 flex items-center gap-3 text-2xl font-black">
                {m.teams.map((t, i) => (
                  <span key={t.id} className="flex items-center gap-2">
                    {i > 0 && <span className="opacity-50">vs</span>}
                    <span className="inline-block h-5 w-5 rounded-md border-2 border-black/30" style={{ background: t.color ?? '#888' }} />
                    {t.name}
                  </span>
                ))}
              </h3>
              <div className="mt-3 flex flex-wrap gap-2">
                <span className="tag bg-brick-yellow text-brick-ink">{m.rallies} RALLIES</span>
                <span className="tag bg-white text-brick-ink">{Math.round(m.duration_s / 60)} MIN</span>
                {m.needs_review && <span className="tag bg-team-b text-white">CALIBRATION NEEDS REVIEW</span>}
              </div>
            </Link>
          ))}
          {matches?.length === 0 && jobs.length === 0 && <p className="font-bold opacity-70">No matches yet: <Link to="/upload" className="underline">upload one</Link>.</p>}
        </div>
      </section>
    </main>
  )
}

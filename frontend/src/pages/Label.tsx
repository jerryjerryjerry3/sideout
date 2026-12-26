import { useCallback, useEffect, useRef, useState } from 'react'
import { useParams } from 'react-router-dom'
import { api, type Event, type MatchFile, type TeamId } from '../lib/api'
import { ACTION_LABEL } from '../lib/matchData'

interface Labels { ball: Record<string, [number, number] | null>; contacts: { frame: number; action: string; team: TeamId | null }[] }
interface EvalResult { [k: string]: unknown }

const ACTIONS: Event['action'][] = ['serve', 'reception', 'set', 'attack', 'block', 'dig', 'freeball', 'overpass', 'dead']

/**
 * Hand-labeling for the test set (Phase 9).
 * Ball: click the ball (or press N for "not visible"); the tool jumps ahead by `step` frames.
 * Contacts: press 1-9 to mark a touch of that action at the current frame (A/B picks the team).
 * Labels are saved to labels.json; `sideout eval MATCH` scores the AI against them.
 */
export default function Label() {
  const { id = '' } = useParams()
  const [m, setM] = useState<MatchFile | null>(null)
  const [frame, setFrame] = useState(0)
  const [step, setStep] = useState(5)
  const [team, setTeam] = useState<TeamId>('A')
  const [labels, setLabels] = useState<Labels>({ ball: {}, contacts: [] })
  const [ev, setEv] = useState<EvalResult | null>(null)
  const img = useRef<HTMLImageElement>(null)

  useEffect(() => {
    api.match(id).then((mm) => { setM(mm); setFrame(mm.rallies[0]?.start_frame ?? 0) })
    fetch(`/api/matches/${id}/labels`).then((r) => r.json()).then(setLabels)
  }, [id])
  const save = useCallback((l: Labels) => {
    setLabels(l)
    fetch(`/api/matches/${id}/labels`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(l) })
  }, [id])

  const markBall = (xy: [number, number] | null) => { save({ ...labels, ball: { ...labels.ball, [frame]: xy } }); setFrame(frame + step) }
  const markContact = (action: string) => save({ ...labels, contacts: [...labels.contacts.filter((c) => c.frame !== frame), { frame, action, team }].sort((a, b) => a.frame - b.frame) })

  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return
      if (e.key === 'n') markBall(null)
      else if (e.key === 'ArrowRight') setFrame((f) => f + (e.shiftKey ? 1 : step))
      else if (e.key === 'ArrowLeft') setFrame((f) => Math.max(0, f - (e.shiftKey ? 1 : step)))
      else if (e.key === 'a') setTeam('A')
      else if (e.key === 'b') setTeam('B')
      else if (/^[1-9]$/.test(e.key)) markContact(ACTIONS[Number(e.key) - 1])
    }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  })

  if (!m) return <main className="p-5 font-bold">Loading…</main>
  const click = (e: React.MouseEvent<HTMLImageElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    markBall([Math.round(((e.clientX - r.left) / r.width) * m.match.width), Math.round(((e.clientY - r.top) / r.height) * m.match.height)])
  }
  const here = labels.ball[frame]
  const nBall = Object.keys(labels.ball).length
  return (
    <main className="mx-auto max-w-7xl px-5 py-6">
      <h1 className="title-block text-3xl">Label · {m.match.title}</h1>
      <p className="mt-1 font-semibold opacity-80">Click the ball · <b>N</b> = not visible · ←/→ step (shift = 1 frame) · <b>1-9</b> = contact ({ACTIONS.map((a, i) => `${i + 1} ${ACTION_LABEL[a]}`).join(', ')}) · <b>A/B</b> = team</p>
      <div className="mt-4 grid gap-5 lg:grid-cols-[1fr_300px]">
        <div className="brick-flat p-3" style={{ ['--brick' as string]: '#1d2433' }}>
          <div className="relative">
            <img ref={img} src={api.frameUrl(id, frame)} onClick={click} className="w-full cursor-crosshair rounded-md" alt={`frame ${frame}`} />
            {here && <div className="pointer-events-none absolute h-6 w-6 -translate-x-1/2 -translate-y-1/2 rounded-md border-4 border-brick-yellow"
              style={{ left: `${(here[0] / m.match.width) * 100}%`, top: `${(here[1] / m.match.height) * 100}%` }} />}
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-2 text-white">
            <button className="btn btn-ghost" onClick={() => setFrame(Math.max(0, frame - step))}>◀</button>
            <input type="number" value={frame} onChange={(e) => setFrame(Number(e.target.value))} className="w-28 rounded-md px-2 py-1 font-bold text-brick-ink" />
            <button className="btn btn-ghost" onClick={() => setFrame(frame + step)}>▶</button>
            <label className="font-bold">step <input type="number" min={1} value={step} onChange={(e) => setStep(Math.max(1, Number(e.target.value)))} className="w-16 rounded-md px-2 py-1 text-brick-ink" /></label>
            <button className="btn btn-ghost" onClick={() => markBall(null)}>No ball (N)</button>
            <span className="ml-auto font-bold">team: <span className={`tag ${team === 'A' ? 'bg-team-a' : 'bg-team-b'} text-white`}>{team}</span></span>
          </div>
        </div>
        <div className="space-y-4">
          <div className="brick-flat p-4">
            <p className="eyebrow">Progress</p>
            <p className="font-black">{nBall} ball frames · {labels.contacts.length} contacts</p>
            <select className="mt-2 w-full rounded-md border-2 border-black/20 px-2 py-1 font-bold text-brick-ink" onChange={(e) => setFrame(Number(e.target.value))} value="">
              <option value="">Jump to rally…</option>
              {m.rallies.map((r) => <option key={r.id} value={r.start_frame}>Rally {r.id + 1} (f{r.start_frame})</option>)}
            </select>
            <button className="btn btn-green mt-3" onClick={() => fetch(`/api/matches/${id}/eval`).then((r) => r.json()).then(setEv)}>Score the AI</button>
          </div>
          {ev && <pre className="brick-flat overflow-x-auto p-3 text-xs font-bold">{JSON.stringify(ev, null, 1)}</pre>}
          <div className="brick-flat max-h-80 overflow-y-auto p-4">
            <p className="eyebrow">Contacts</p>
            {labels.contacts.map((c) => (
              <div key={c.frame} className="flex items-center gap-2 text-sm font-bold">
                <button className="underline" onClick={() => setFrame(c.frame)}>f{c.frame}</button> {ACTION_LABEL[c.action]} · {c.team}
                <button className="ml-auto" onClick={() => save({ ...labels, contacts: labels.contacts.filter((x) => x.frame !== c.frame) })}>✕</button>
              </div>
            ))}
          </div>
        </div>
      </div>
    </main>
  )
}

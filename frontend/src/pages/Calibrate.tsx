import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react'
import { Link, useParams } from 'react-router-dom'
import OverheadCourt from '../components/OverheadCourt'
import { api, type CameraView, type MatchFile } from '../lib/api'
import {
  apply, COURT_LINES, homographyFromKeypoints, invert, KEYPOINT_LABELS, KEYPOINTS,
  reprojectionError, type Pt,
} from '../lib/court'

type Points = Record<string, Pt>

/** Pointer position in the SVG's user units (= video pixels). */
function svgPoint(svg: SVGSVGElement, e: { clientX: number; clientY: number }): Pt {
  const p = svg.createSVGPoint()
  p.x = e.clientX
  p.y = e.clientY
  const q = p.matrixTransform(svg.getScreenCTM()!.inverse())
  return [q.x, q.y]
}

export default function Calibrate() {
  const { id = '' } = useParams()
  const [match, setMatch] = useState<MatchFile | null>(null)
  const [viewId, setViewId] = useState(0)
  const [points, setPoints] = useState<Points>({})
  const [active, setActive] = useState<string>('far_left')
  const [dragging, setDragging] = useState<string | null>(null)
  const [hover, setHover] = useState<Pt | null>(null)
  const [frame, setFrame] = useState<number | null>(null) // null = player-free background
  const [status, setStatus] = useState<string>('')
  const [bust, setBust] = useState(0)
  const svgRef = useRef<SVGSVGElement>(null)

  useEffect(() => { api.match(id).then(setMatch).catch((e) => setStatus(String(e))) }, [id])
  const view: CameraView | undefined = match?.views.find((v) => v.id === viewId)
  const resetToSaved = () => setPoints({ ...(view?.homography?.image_points ?? {}) })
  useEffect(resetToSaved, [view]) // eslint-disable-line react-hooks/exhaustive-deps

  const H = useMemo(() => homographyFromKeypoints(points), [points])
  const Hinv = useMemo(() => (H ? invert(H) : null), [H])
  const err = H ? reprojectionError(H, points) : null
  const dirty = JSON.stringify(points) !== JSON.stringify(view?.homography?.image_points ?? {})
  const hoverCourt = H && hover ? apply(H, hover) : null
  const inCourt = hoverCourt && hoverCourt[0] >= 0 && hoverCourt[0] <= 9 && hoverCourt[1] >= 0 && hoverCourt[1] <= 18

  if (!match || !view) return <main className="mx-auto max-w-6xl px-6 py-16 text-stone-500">{status || 'Loading…'}</main>
  const { width: W, height: Hh } = match.match
  const viewFrames = match.view_segments.filter((s) => s.view_id === viewId)
  const imgSrc = frame === null ? api.fileUrl(id, view.background_path) : api.frameUrl(id, frame)
  const stability = (match.processing.court?.stability as Record<string, { max_corner_drift_px: number | null }> | undefined)?.[viewId]

  const onDown = (e: PointerEvent<SVGSVGElement>) => {
    const p = svgPoint(svgRef.current!, e)
    // grab an existing handle within 12 px, else place the active keypoint
    const near = Object.entries(points).find(([, q]) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 12)
    if (near) { setDragging(near[0]); setActive(near[0]); return }
    setPoints((s) => ({ ...s, [active]: p }))
    advanceFrom(active, { ...points, [active]: p })
  }
  /** Select the next keypoint (in list order, wrapping) that isn't placed yet. */
  const advanceFrom = (name: string, placed: Points) => {
    const order = Object.keys(KEYPOINTS)
    const i = order.indexOf(name)
    const next = [...order.slice(i + 1), ...order.slice(0, i)].find((n) => !(n in placed))
    if (next) setActive(next)
  }
  const onUp = () => {
    // After a drag, don't leave the dragged point active, or the next click would move it again.
    if (dragging) advanceFrom(dragging, points)
    setDragging(null)
  }
  const onMove = (e: PointerEvent<SVGSVGElement>) => {
    const p = svgPoint(svgRef.current!, e)
    setHover(p)
    if (dragging) setPoints((s) => ({ ...s, [dragging]: p }))
  }

  const save = async () => {
    setStatus('Saving…')
    try {
      const v = await api.saveCalibration(id, viewId, points)
      setMatch({ ...match, views: match.views.map((x) => (x.id === v.id ? v : x)) })
      setBust((b) => b + 1)
      setStatus(`Saved manual calibration · ${v.homography!.reprojection_error_px.toFixed(2)} px`)
    } catch (e) { setStatus(`Error: ${(e as Error).message}`) }
  }

  const h = view.homography
  return (
    <main className="mx-auto max-w-6xl px-6 py-10">
      <Link to="/" className="eyebrow hover:text-accent">← Matches</Link>
      <div className="mt-3 flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="eyebrow">Court calibration · Phase 1</p>
          <h1 className="mt-1 text-3xl font-semibold tracking-tight">{match.match.title}</h1>
          <p className="text-stone-500">{match.match.event}</p>
        </div>
        {match.views.length > 1 && (
          <div className="flex gap-1">
            {match.views.map((v) => (
              <button key={v.id} onClick={() => setViewId(v.id)}
                className={`rounded px-3 py-1 font-mono text-xs ${v.id === viewId ? 'bg-stone-900 text-white dark:bg-white dark:text-stone-900' : 'border border-stone-300 dark:border-stone-700'}`}>
                VIEW {v.id}{v.needs_review ? ' !' : ''}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="mt-8 grid gap-6 lg:grid-cols-[1fr_260px]">
        {/* camera view with projected court */}
        <section>
          <div className="overflow-hidden rounded-lg border border-stone-200 bg-black dark:border-stone-800">
            <svg ref={svgRef} viewBox={`0 0 ${W} ${Hh}`} className="block w-full cursor-crosshair touch-none select-none"
              onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp}
              onPointerLeave={() => { setDragging(null); setHover(null) }}>
              <image href={imgSrc} width={W} height={Hh} />
              {Hinv && Object.entries(COURT_LINES).map(([n, [a, b]]) => {
                const A = apply(Hinv, a), B = apply(Hinv, b)
                return <line key={n} x1={A[0]} y1={A[1]} x2={B[0]} y2={B[1]} stroke="#fbbf24" strokeWidth={2} opacity={0.9} />
              })}
              {Object.entries(points).map(([n, [x, y]]) => (
                <g key={n}>
                  <circle cx={x} cy={y} r={7} fill={n === active ? '#e8590c' : '#ec4899'} stroke="white" strokeWidth={2} />
                  <text x={x + 10} y={y - 10} fontSize={13} fill="white" stroke="black" strokeWidth={3} paintOrder="stroke">{n}</text>
                </g>
              ))}
            </svg>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-3 text-sm">
            <label className="eyebrow">Frame</label>
            <select className="rounded border border-stone-300 bg-transparent px-2 py-1 text-xs dark:border-stone-700"
              value={frame ?? ''} onChange={(e) => setFrame(e.target.value === '' ? null : Number(e.target.value))}>
              <option value="">Player-free background (median)</option>
              {viewFrames.slice(0, 400).filter((_, i) => i % 4 === 0).map((s) => {
                const f = Math.round((s.start + s.end) / 2)
                const t = f / match.match.fps
                return <option key={f} value={f}>{`${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')} · frame ${f}`}</option>
              })}
            </select>
            <span className="font-mono text-xs text-stone-500">
              {hover ? `px ${hover[0].toFixed(0)}, ${hover[1].toFixed(0)}` : 'hover the image'}
              {hoverCourt && ` → court ${hoverCourt[0].toFixed(2)} m, ${hoverCourt[1].toFixed(2)} m ${inCourt ? '· IN' : '· OUT'}`}
            </span>
          </div>
          <p className="mt-2 text-sm text-stone-500">
            Click to place the highlighted keypoint, drag a handle to adjust. Any 4+ points across both sidelines work;
            more points average out click error. Yellow lines show the court model projected through the current homography.
          </p>
        </section>

        {/* side panel */}
        <aside className="space-y-6">
          <div className="rounded-lg border border-stone-200 p-3 dark:border-stone-800">
            <p className="eyebrow mb-2">Overhead (live)</p>
            <OverheadCourt className="mx-auto w-full max-w-[220px]"
              dots={hoverCourt ? [{ id: 'cursor', xy: hoverCourt, r: 0.25 }] : []} />
          </div>

          <div className="space-y-1 text-sm">
            <p className="eyebrow mb-2">Calibration</p>
            <Row k="Source" v={dirty ? 'edited (unsaved)' : h?.source ?? '—'} />
            <Row k="Confidence" v={h ? h.confidence.toFixed(2) : '—'} warn={view.needs_review} />
            <Row k="Keypoints" v={`${Object.keys(points).length} / 10`} />
            <Row k="Reproj. error" v={err !== null ? `${err.toFixed(2)} px` : 'need 4 pts'} />
            {stability?.max_corner_drift_px != null && <Row k="Drift across match" v={`${stability.max_corner_drift_px} px`} />}
            {Object.entries(view.line_scores).map(([k, v]) => <Row key={k} k={`line · ${k}`} v={v.toFixed(2)} />)}
          </div>

          <div>
            <p className="eyebrow mb-2">Place keypoint</p>
            <ul className="space-y-0.5 text-sm">
              {Object.keys(KEYPOINTS).map((n) => (
                <li key={n} className="flex items-center gap-2">
                  <button onClick={() => setActive(n)}
                    className={`flex-1 rounded px-2 py-0.5 text-left ${n === active ? 'bg-accent/15 text-accent' : 'hover:bg-stone-100 dark:hover:bg-stone-900'}`}>
                    <span className={n in points ? '' : 'text-stone-400'}>{KEYPOINT_LABELS[n]}</span>
                  </button>
                  {n in points && (
                    <button aria-label={`remove ${n}`} className="text-xs text-stone-400 hover:text-red-500"
                      onClick={() => setPoints(({ [n]: _, ...rest }) => rest)}>✕</button>
                  )}
                </li>
              ))}
            </ul>
          </div>

          <div className="flex flex-wrap gap-2">
            <button disabled={!H || !dirty} onClick={save}
              className="rounded bg-stone-900 px-3 py-1.5 text-sm text-white disabled:opacity-30 dark:bg-white dark:text-stone-900">Save calibration</button>
            <button onClick={resetToSaved} className="rounded border border-stone-300 px-3 py-1.5 text-sm dark:border-stone-700">Revert</button>
            <button onClick={() => { setPoints({}); setActive('far_left') }} className="rounded border border-stone-300 px-3 py-1.5 text-sm dark:border-stone-700">Clear (4-click)</button>
          </div>
          {status && <p className="font-mono text-xs text-stone-500">{status}</p>}
        </aside>
      </div>

      <section className="mt-12">
        <p className="eyebrow mb-3">Bird's-eye check: the camera image warped through the saved homography</p>
        <img src={`${api.fileUrl(id, `view${viewId}_topdown.jpg`)}?v=${bust}`} alt="top-down warp"
          className="max-h-[520px] rounded border border-stone-200 dark:border-stone-800" />
      </section>
    </main>
  )
}

function Row({ k, v, warn }: { k: string; v: string; warn?: boolean }) {
  return (
    <div className="flex justify-between gap-4 border-b border-stone-200/70 py-1 dark:border-stone-800">
      <span className="text-stone-500">{k}</span>
      <span className={`font-mono ${warn ? 'text-red-500' : ''}`}>{v}{warn ? ' · review' : ''}</span>
    </div>
  )
}

import { useId, type ReactNode } from 'react'
import { COURT_L, COURT_W, type Pt } from '../lib/court'

export interface CourtDot {
  id: string | number
  xy: Pt                    // court metres
  color?: string
  label?: string
  r?: number
  ring?: boolean            // highlight (e.g. the player touching the ball)
  faded?: boolean           // low confidence
}

interface Props {
  dots?: CourtDot[]
  path?: Pt[]               // ball path
  ball?: Pt | null
  margin?: number           // free-zone margin, metres
  className?: string
  children?: ReactNode      // extra SVG in court-metre coordinates (heatmaps)
}

/** Studded block token: a rounded square brick with one stud on top. */
export function BlockToken({ x, y, color, label, s = 0.75, ring, faded }: { x: number; y: number; color: string; label?: string; s?: number; ring?: boolean; faded?: boolean }) {
  const h = s / 2
  return (
    <g transform={`translate(${x} ${y})`} opacity={faded ? 0.5 : 1}>
      {ring && <rect x={-h - 0.18} y={-h - 0.18} width={s + 0.36} height={s + 0.36} rx={0.2} fill="none" stroke="#ffcc00" strokeWidth={0.12} />}
      <rect x={-h} y={-h + 0.1} width={s} height={s} rx={0.14} fill="black" opacity={0.35} />
      <rect x={-h} y={-h} width={s} height={s} rx={0.14} fill={color} stroke="rgba(0,0,0,.45)" strokeWidth={0.05} />
      <circle r={s * 0.27} cy={0.04} fill="black" opacity={0.25} />
      <circle r={s * 0.27} fill={color} stroke="rgba(255,255,255,.55)" strokeWidth={0.05} />
      {label && <text y={0.12} textAnchor="middle" fontSize={0.34} fontWeight={900} fill="white" stroke="rgba(0,0,0,.5)" strokeWidth={0.03} paintOrder="stroke">{label}</text>}
    </g>
  )
}

/**
 * Top-down 9 × 18 m court in an SVG whose user units are metres, styled as a
 * studded baseplate. Far court (y = 0) is at the top (the camera's view).
 */
export default function OverheadCourt({ dots = [], path, ball, margin = 2, className, children }: Props) {
  const m = margin
  const uid = useId().replace(/:/g, '')
  return (
    <svg viewBox={`${-m} ${-m} ${COURT_W + 2 * m} ${COURT_L + 2 * m}`} className={className} role="img" aria-label="Overhead court">
      <defs>
        <pattern id={`studs-${uid}`} width={1} height={1} patternUnits="userSpaceOnUse">
          <circle cx={0.5} cy={0.53} r={0.3} fill="black" opacity={0.12} />
          <circle cx={0.5} cy={0.5} r={0.3} fill="white" opacity={0.16} />
        </pattern>
      </defs>
      <rect x={-m} y={-m} width={COURT_W + 2 * m} height={COURT_L + 2 * m} fill="#2f7fd1" rx={0.4} />
      <rect x={0} y={0} width={COURT_W} height={COURT_L} fill="#ff9a3c" />
      <rect x={0} y={6} width={COURT_W} height={6} fill="#ffb867" />
      <rect x={-m} y={-m} width={COURT_W + 2 * m} height={COURT_L + 2 * m} fill={`url(#studs-${uid})`} />
      <g stroke="white" strokeWidth={0.1} fill="none">
        <rect x={0} y={0} width={COURT_W} height={COURT_L} />
        <line x1={0} y1={6} x2={COURT_W} y2={6} />
        <line x1={0} y1={12} x2={COURT_W} y2={12} />
      </g>
      <rect x={-0.6} y={8.88} width={COURT_W + 1.2} height={0.24} rx={0.08} fill="#1d2433" />
      <rect x={-0.75} y={8.75} width={0.3} height={0.5} rx={0.08} fill="#ffcc00" stroke="#1d2433" strokeWidth={0.05} />
      <rect x={COURT_W + 0.45} y={8.75} width={0.3} height={0.5} rx={0.08} fill="#ffcc00" stroke="#1d2433" strokeWidth={0.05} />
      {children}
      {path && path.length > 1 && (
        <polyline points={path.map((p) => p.join(',')).join(' ')} fill="none" stroke="#ffcc00" strokeWidth={0.16}
          strokeLinejoin="round" strokeLinecap="round" strokeDasharray="0.3 0.2" />
      )}
      {dots.map((d) => <BlockToken key={d.id} x={d.xy[0]} y={d.xy[1]} color={d.color ?? 'var(--color-accent)'} label={d.label} s={(d.r ?? 0.38) * 2} ring={d.ring} faded={d.faded} />)}
      {ball && (
        <g transform={`translate(${ball[0]} ${ball[1]})`}>
          <circle r={0.34} fill="#1d2433" opacity={0.3} cy={0.06} />
          <circle r={0.3} fill="#ffe14d" stroke="#1d2433" strokeWidth={0.07} />
          <path d="M -0.3 0 Q 0 -0.15 0.3 0 M 0 -0.3 Q 0.12 0 0 0.3" stroke="#1f6feb" strokeWidth={0.06} fill="none" />
        </g>
      )}
    </svg>
  )
}

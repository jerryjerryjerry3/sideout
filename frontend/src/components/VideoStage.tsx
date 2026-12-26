import { useEffect, useRef } from 'react'
import type { BallFile, Event, PlayerRow } from '../lib/api'
import { apply, COURT_LINES, invert, type Mat3, type Pt } from '../lib/court'
import { YouTubeVideo } from '../lib/youtube'
import { ACTION_COLOR, ACTION_LABEL, SKELETON, teamHex } from '../lib/matchData'

export interface Overlays { players: boolean; skeleton: boolean; ball: boolean; court: boolean; actions: boolean; status: boolean }

interface Props {
  youtubeId?: string             // hosted build: YouTube player, overlays in a panel beside it
  src: string
  width: number
  height: number
  fps: number
  H: Mat3 | null                 // image → court
  ball: BallFile | null
  players: (frame: number) => PlayerRow[]
  events: Event[]                // events of the rally on screen
  overlays: Overlays
  videoRef: React.RefObject<HTMLVideoElement | null>
  onFrame: (f: number) => void
  children?: React.ReactNode   // HTML overlays (banners) on top of the video
}

/** Chunky rounded rectangle helper. */
function rrect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath()
  ctx.roundRect(x, y, w, h, r)
}

/** A studded brick label: block with a stud row on top and bold text. */
function brickLabel(ctx: CanvasRenderingContext2D, x: number, y: number, text: string, color: string, sub?: string) {
  ctx.font = '900 15px ui-rounded, system-ui, sans-serif'
  const w = Math.max(ctx.measureText(text).width, sub ? ctx.measureText(sub).width * 0.8 : 0) + 18
  const h = sub ? 36 : 24
  const bx = x - w / 2, by = y - h - 8
  ctx.fillStyle = 'rgba(0,0,0,.45)'; rrect(ctx, bx, by + 4, w, h, 5); ctx.fill()
  ctx.fillStyle = color; rrect(ctx, bx, by, w, h, 5); ctx.fill()
  ctx.lineWidth = 2; ctx.strokeStyle = 'rgba(0,0,0,.45)'; ctx.stroke()
  // studs
  const n = Math.max(1, Math.floor(w / 16))
  for (let i = 0; i < n; i++) {
    const sx = bx + (w / n) * (i + 0.5)
    ctx.fillStyle = 'rgba(0,0,0,.35)'; rrect(ctx, sx - 5, by - 4, 10, 5, 2); ctx.fill()
    ctx.fillStyle = color; rrect(ctx, sx - 5, by - 6, 10, 5, 2); ctx.fill()
  }
  ctx.fillStyle = 'white'; ctx.strokeStyle = 'rgba(0,0,0,.6)'; ctx.lineWidth = 3
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
  ctx.strokeText(text, x, by + 12); ctx.fillText(text, x, by + 12)
  if (sub) {
    ctx.font = '800 11px ui-rounded, system-ui, sans-serif'
    ctx.strokeText(sub, x, by + 27); ctx.fillText(sub, x, by + 27)
  }
}

export default function VideoStage({ youtubeId, src, width, height, fps, H, ball, players, events, overlays, videoRef, onFrame, children }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const Hinv = useRef<Mat3 | null>(null)
  useEffect(() => { Hinv.current = H ? invert(H) : null }, [H])
  const lastFrame = useRef(-1)
  const ytHost = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!youtubeId || !ytHost.current) return
    const yt = new YouTubeVideo(ytHost.current, youtubeId)
    videoRef.current = yt as unknown as HTMLVideoElement
    return () => { yt.destroy(); videoRef.current = null }
  }, [youtubeId, videoRef])
  const props = useRef({ ball, players, events, overlays })
  props.current = { ball, players, events, overlays }

  useEffect(() => {
    let raf = 0
    const draw = () => {
      raf = requestAnimationFrame(draw)
      const v = videoRef.current, c = canvas.current
      if (!v || !c) return
      const f = Math.round(v.currentTime * fps)
      const { ball, players, events, overlays } = props.current
      if (f !== lastFrame.current) { lastFrame.current = f; onFrame(f) }
      const ctx = c.getContext('2d')!
      ctx.clearRect(0, 0, width, height)
      ctx.lineCap = 'round'; ctx.lineJoin = 'round'

      if (overlays.court && Hinv.current) {
        ctx.strokeStyle = 'rgba(255,204,0,.85)'; ctx.lineWidth = 4
        for (const [a, b] of Object.values(COURT_LINES)) {
          const p = apply(Hinv.current, a as Pt), q = apply(Hinv.current, b as Pt)
          ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke()
        }
      }

      const rows = players(f)
      if (overlays.players || overlays.skeleton) {
        for (const r of rows) {
          const [gid, team, x1, y1, x2, y2, conf] = r
          const col = teamHex(team)
          if (overlays.skeleton) {
            const kp = r[10] ?? [], kc = r[11] ?? []
            ctx.strokeStyle = col; ctx.lineWidth = 6
            for (const [a, b] of SKELETON) {
              if (kc[a] < 30 || kc[b] < 30) continue
              ctx.beginPath(); ctx.moveTo(kp[2 * a], kp[2 * a + 1]); ctx.lineTo(kp[2 * b], kp[2 * b + 1]); ctx.stroke()
            }
            ctx.fillStyle = 'white'
            for (let j = 0; j < 17; j++) if (kc[j] >= 30) { ctx.fillRect(kp[2 * j] - 3, kp[2 * j + 1] - 3, 6, 6) }
          }
          if (overlays.players) {
            ctx.globalAlpha = conf < 0.5 ? 0.55 : 1
            ctx.strokeStyle = 'rgba(0,0,0,.5)'; ctx.lineWidth = 6; rrect(ctx, x1, y1, x2 - x1, y2 - y1, 8); ctx.stroke()
            ctx.strokeStyle = col; ctx.lineWidth = 3.5; rrect(ctx, x1, y1, x2 - x1, y2 - y1, 8); ctx.stroke()
            // studded ID tag
            const tag = String(gid % 10000)
            ctx.font = '900 12px ui-rounded, system-ui, sans-serif'
            const tw = ctx.measureText(tag).width + 12
            ctx.fillStyle = col; rrect(ctx, x1, y1 - 18, tw, 16, 4); ctx.fill()
            ctx.fillStyle = 'rgba(255,255,255,.5)'; ctx.beginPath(); ctx.arc(x1 + tw / 2, y1 - 20, 3.5, 0, 7); ctx.fill()
            ctx.fillStyle = 'white'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(tag, x1 + tw / 2, y1 - 9.5)
            ctx.globalAlpha = 1
          }
        }
      }

      if (overlays.ball && ball) {
        // chunky block trail, last 20 frames
        for (let k = 20; k >= 0; k--) {
          const b = ball.frames[String(f - k)]
          if (!b) continue
          const s = 14 - k * 0.5
          ctx.globalAlpha = (1 - k / 22) * (b[3] ? 1 : 0.5)
          ctx.fillStyle = k === 0 ? '#ffe14d' : '#ffcc00'
          ctx.strokeStyle = 'rgba(0,0,0,.55)'; ctx.lineWidth = 2
          rrect(ctx, b[0] - s / 2, b[1] - s / 2, s, s, 3); ctx.fill(); ctx.stroke()
        }
        ctx.globalAlpha = 1
        const b = ball.frames[String(f)]
        if (b) {
          ctx.fillStyle = 'white'; ctx.font = '800 11px ui-rounded, system-ui'; ctx.textAlign = 'left'
          ctx.strokeStyle = 'rgba(0,0,0,.7)'; ctx.lineWidth = 3
          const t = `${Math.round(b[2] * 100)}%${b[3] ? '' : ' interp'}`
          ctx.strokeText(t, b[0] + 11, b[1] - 9); ctx.fillText(t, b[0] + 11, b[1] - 9)
        }
      }

      if (overlays.actions) {
        for (const e of events) {
          const age = f - e.frame
          if (age < 0 || age > fps * 1.2) continue
          const b = ball?.frames[String(e.frame)]
          const pr = rows.find((r) => r[0] === e.player_track)
          const x = b ? b[0] : pr ? (pr[2] + pr[4]) / 2 : width / 2
          const y = pr ? pr[3] : b ? b[1] - 20 : 80
          ctx.globalAlpha = Math.min(1, 1.6 - age / (fps * 1.2) * 1.2)
          brickLabel(ctx, x, y, `${ACTION_LABEL[e.action] ?? e.action}${e.subtype ? ` · ${e.subtype.toUpperCase()}` : ''}`,
            e.flagged ? '#64748b' : ACTION_COLOR[e.action] ?? '#ff7a00', `${Math.round(e.confidence * 100)}% conf${e.flagged ? ' · CHECK' : ''}`)
          ctx.globalAlpha = 1
        }
      }
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [fps, width, height, videoRef, onFrame])

  if (youtubeId) {
    // YouTube doesn't allow anything drawn on top of its player, so the AI view sits beside it
    const ratio = { aspectRatio: `${width}/${height}` }
    return (
      <div className="grid gap-3 lg:grid-cols-2">
        <div ref={ytHost} className="overflow-hidden rounded-lg bg-black [&>iframe]:h-full [&>iframe]:w-full" style={ratio} />
        <div className="relative overflow-hidden rounded-lg" style={{ ...ratio, background: '#2b4a63' }}>
          <canvas ref={canvas} width={width} height={height} className="absolute inset-0 h-full w-full" />
          {children}
        </div>
      </div>
    )
  }
  return (
    <div className="relative overflow-hidden rounded-lg bg-black" style={{ aspectRatio: `${width}/${height}` }}>
      <video ref={videoRef} src={src} className="absolute inset-0 h-full w-full" preload="metadata" playsInline muted />
      <canvas ref={canvas} width={width} height={height} className="pointer-events-none absolute inset-0 h-full w-full" />
      {children}
    </div>
  )
}

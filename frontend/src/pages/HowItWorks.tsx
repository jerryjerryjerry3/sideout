import { useEffect, useState } from 'react'
import { api, type MatchFile } from '../lib/api'

const STAGES = [
  { key: 'court', color: '#ffcc00', title: '1 · Court mapping', body: 'A median background frame per camera view → court colour mask → RANSAC sidelines and end line → grid search for the far corners against painted-line evidence → homography to a 9 × 18 m court. A 3D camera is recovered from the homography and checked against the net height.' },
  { key: 'players', color: '#39a7ff', title: '2 · Players + pose', body: 'YOLO11-pose with ByteTrack, reset at every hard cut. Feet are projected onto the court; tracklets are stitched by position, speed and jersey colour; officials and bench players are filtered out; teams come from jersey colour first, court side second.' },
  { key: 'ball', color: '#2fbf4a', title: '3 · Ball tracking', body: 'Detector candidates plus motion/colour blobs are rescored by a small patch CNN trained on this match with pseudo-labels (no hand labels). A physics-weighted chain search links them, gaps are filled, a Kalman/RTS smoother runs, and 3D arcs are fitted where the flight is long enough.' },
  { key: 'rallies', color: '#e5322d', title: '4 · Rallies + score', body: 'Rally windows come from ball activity inside each shot. Scoreboard OCR is made rule-consistent (sets to 25/15, win by 2) and gives the point winner; the server side comes from who stands behind the far end line.' },
  { key: 'events', color: '#8b5cf6', title: '5 · Touches + actions', body: 'A touch is marked when the ball reaches a player’s skeleton and its path changes by more than gravity explains, even when hands hide the ball for a moment. Each touch is then named from where on the body the ball is met, where it goes next, how near the net it is and what usually follows what.' },
  { key: 'stats', color: '#14b8a6', title: '6 · Stats + heatmaps', body: 'Pure functions over the events (unit-tested): kills, errors, hitting %, aces, passing 0–3, digs, blocks, assists, side-out and point-scoring %, by rotation. Every edit in the UI recomputes them.' },
  { key: 'summaries', color: '#ff7a00', title: '7 · Summaries', body: 'Rally summaries and a scouting report written only from the structured data: a deterministic template by default, or Claude (opt-in) told to invent nothing and hedge on low-confidence events.' },
]

export default function HowItWorks() {
  const [m, setM] = useState<MatchFile | null>(null)
  useEffect(() => { api.matches().then((ms) => ms[0] && api.match(ms[0].id).then(setM)) }, [])
  return (
    <main className="mx-auto max-w-5xl px-5 py-8">
      <h1 className="title-block text-4xl">How it works</h1>
      <p className="mt-2 font-semibold opacity-80">Seven stages, each writing structured data the next one builds on. Numbers below come from the latest processed match{m ? ` (${m.match.title})` : ''}.</p>
      <div className="mt-6 space-y-5">
        {STAGES.map((s) => {
          const p = m?.processing?.[s.key] as Record<string, unknown> | undefined
          return (
            <section key={s.key} className="brick-flat p-5" style={{ ['--brick' as string]: s.color }}>
              <div className="rounded-lg bg-white/90 p-4 text-brick-ink">
                <h2 className="text-xl font-black">{s.title}</h2>
                <p className="mt-2 font-semibold">{s.body}</p>
                {p && (
                  <div className="mt-3 flex flex-wrap gap-2">
                    {Object.entries(p).filter(([, v]) => typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean').slice(0, 10).map(([k, v]) => (
                      <span key={k} className="tag bg-brick-yellow text-brick-ink">{k.replace(/_/g, ' ')}: {String(v)}</span>
                    ))}
                  </div>
                )}
              </div>
            </section>
          )
        })}
      </div>
      <div className="brick-flat mt-8 p-5">
        <h2 className="text-xl font-black">Accuracy, honestly</h2>
        <p className="mt-2 font-semibold">
          There are no hand labels yet, so the figures above are internal checks (stability, agreement with court side,
          pseudo-label validation, OCR consistency), not accuracy against ground truth. The labeling tool (Phase 9) creates
          that test set; until then, treat event-level stats as indicative.
        </p>
      </div>
    </main>
  )
}

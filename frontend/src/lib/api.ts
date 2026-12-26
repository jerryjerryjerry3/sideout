import { fetchPacked, HOSTED } from './hosted'
// Typed client for the FastAPI backend. Types mirror backend/sideout/schema.py.
import type { Mat3, Pt } from './court'

export type TeamId = 'A' | 'B'

export interface HomographyModel {
  H: Mat3
  image_points: Record<string, Pt>
  source: 'auto' | 'manual'
  confidence: number
  reprojection_error_px: number
}

export interface CameraView {
  id: number
  homography: HomographyModel | null
  line_scores: Record<string, number>
  sample_frame: number
  background_path: string
  n_samples: number
  needs_review: boolean
}

export interface ViewSegment { start: number; end: number; view_id: number | null }
export interface TeamInfo { id: TeamId; name: string; color: string | null }

export interface Event {
  frame: number
  action: 'serve' | 'reception' | 'set' | 'attack' | 'block' | 'dig' | 'freeball' | 'overpass' | 'dead'
  subtype: string | null
  team: TeamId | null
  player_track: number | null
  confidence: number
  court_xy: Pt | null
  rating: number | null
  side: 'far' | 'near' | null
  out_speed_kmh: number | null
  flagged: boolean
  edited: boolean
  added?: boolean                // placed by hand
  rule_action?: string | null
  model?: 'rules' | 'learned' | null
}

export interface Rally {
  id: number
  set_number: number | null
  start_frame: number
  end_frame: number
  serve_frame: number | null
  last_ball_frame?: number | null
  shot?: number | null
  clip_path: string | null
  serving_team: TeamId | null
  rotation: number | null
  rotations: Record<TeamId, number> | null
  score_before: [number, number] | null
  score_after: [number, number] | null
  sets_before: [number, number] | null
  winner: TeamId | null
  winner_source: 'ocr' | 'inferred' | 'manual' | null
  scored: boolean
  reviewed?: boolean             // checked on the Train page
  end_reason: string | null
  events: Event[]
  summary: string | null
  confidence: number
}

export interface Shot { id: number; start: number; end: number; far_team: TeamId | null; near_team: TeamId | null }

export interface StatLine {
  kills: number; attack_errors: number; attempts: number; hitting_pct: number | null
  aces: number; service_errors: number; serves: number
  receptions: number; reception_errors: number; reception_avg: number | null
  digs: number; block_solos: number; block_assists: number; total_blocks: number
  set_assists: number; points: number
  sideout_pct?: number | null; point_scoring_pct?: number | null
  rallies_served?: number; rallies_received?: number
  by_rotation?: Record<string, { served: number; won_serving: number; received: number; won_receiving: number; sideout_pct: number | null; point_scoring_pct: number | null }>
  team?: TeamId | null
}
export interface Stats { teams: Record<TeamId, StatLine>; players: Record<string, StatLine> }

export interface HeatPoint { x: number; y: number; team: TeamId | null; player: number | null; set: number | null; rotation: number | null; rally: number; conf: number | null; action?: string }

export interface MatchFile {
  schema_version: string
  match: {
    id: string; title: string; event: string; date: string | null; youtube_id?: string
    teams: TeamInfo[]; video_path: string; fps: number; frame_count: number
    width: number; height: number; source_kind: 'ai_vision' | 'ground_truth'
  }
  views: CameraView[]
  view_segments: ViewSegment[]
  shots: Shot[]
  files: Record<string, string>
  rallies: Rally[]
  stats: { match?: Stats; by_set?: Record<string, Stats>; scouting_report?: { text: string; source: string } }
  heatmaps: Record<'serve_landing' | 'attack_landing' | 'positions' | 'digs', HeatPoint[]>
  processing: Record<string, Record<string, unknown>>
}

export interface MatchSummary {
  reviewed?: number
  id: string; title: string; event: string; teams: TeamInfo[]
  duration_s: number; rallies: number; source_kind: string; views: number
  needs_review: boolean
}

// tracks/chunk_XXXXX.json → frames[f] = rows:
// [gid, team, x1, y1, x2, y2, conf, court_x, court_y, reliable, kp_xy(34), kp_conf(17)]
export type PlayerRow = [number, TeamId | null, number, number, number, number, number, number, number, number, number[], number[]]
export interface TrackChunk { frames: Record<string, PlayerRow[]> }
// ball.json → frames[f] = [x, y, conf, visible, court_x, court_y, height_m]
export type BallRow = [number, number, number, number, number | null, number | null, number | null]
export interface BallFile { fps: number; frames: Record<string, BallRow>; segments: { start: number; end: number; speed_kmh?: number }[] }
export interface TracksIndex { skeleton: [number, number][]; tracks: Record<string, { team: TeamId | null; role: string }> }

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? r.statusText)
  return r.json()
}
const send = (method: string, url: string, body: unknown) =>
  fetch(url, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export interface EditResult { rally: Rally; stats: MatchFile['stats']; heatmaps: MatchFile['heatmaps'] }

export interface ActionModelReport {
  labels: number; active: boolean; reason: string
  by_action?: Record<string, number>; real_touches?: number; rules_accuracy?: number | null; model_accuracy?: number | null; dead_accuracy?: number | null
  mistakes?: Record<string, number>; relabelled?: Record<string, number>
  github?: { state: 'off' | 'unchanged' | 'pushed' | 'saved' | 'failed'; detail?: string }
}

export interface UploadJob {
  id: string; title: string; event: string; teams: [string, string]
  state: 'queued' | 'running' | 'done' | 'failed'; stage: string | null; error: string | null
  stages: { name: string; label: string; state: 'pending' | 'running' | 'done' | 'failed'; seconds: number | null }[]
  progress: number; created: number
}

export const api = {
  uploads: () => HOSTED ? Promise.resolve([] as UploadJob[]) : fetch('/api/uploads').then(json<UploadJob[]>),
  retryUpload: (id: string) => send('POST', `/api/uploads/${id}/retry`, {}).then(json<UploadJob>),
  actionModel: () => fetch('/api/actions/model').then(json<ActionModelReport>),
  trainActions: () => send('POST', '/api/actions/train', {}).then(json<ActionModelReport>),
  matches: () => fetch(HOSTED ? '/data/matches.json' : '/api/matches').then(json<MatchSummary[]>),
  match: (id: string) => fetch(HOSTED ? `/data/${id}/match.json` : `/api/matches/${id}`).then(json<MatchFile>),
  fileUrl: (id: string, name: string) => `/api/matches/${id}/files/${name}`,
  frameUrl: (id: string, frame: number) => `/api/matches/${id}/frame/${frame}.jpg`,
  videoUrl: (id: string) => `/api/matches/${id}/video`,
  clipUrl: (id: string, rally: number) => `/api/matches/${id}/clips/${rally}.mp4`,
  file: <T,>(id: string, name: string) => HOSTED
    ? fetchPacked<T>(`/data/${id}/${name.replace(/\.json$/, '.bin')}`)
    : fetch(`/api/matches/${id}/files/${name}`).then(json<T>),
  saveCalibration: (id: string, view: number, image_points: Record<string, Pt>) =>
    send('POST', `/api/matches/${id}/views/${view}/calibration`, { image_points }).then(json<CameraView>),
  editEvent: (id: string, rally: number, idx: number, patch: Partial<Event> & { delete?: boolean }) =>
    send('PATCH', `/api/matches/${id}/rallies/${rally}/events/${idx}`, patch).then(json<EditResult>),
  addEvent: (id: string, rally: number, ev: { frame: number; action: Event['action']; team?: TeamId; xy?: Pt; player_track?: number }) =>
    send('POST', `/api/matches/${id}/rallies/${rally}/events`, ev).then(json<EditResult>),
  confirmRally: (id: string, rally: number) =>
    send('POST', `/api/matches/${id}/rallies/${rally}/confirm`, {}).then(json<EditResult>),
  editRally: (id: string, rally: number, patch: { winner?: TeamId; serving_team?: TeamId }) =>
    send('PATCH', `/api/matches/${id}/rallies/${rally}`, patch).then(json<EditResult>),
}

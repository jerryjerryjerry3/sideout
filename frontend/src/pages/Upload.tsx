import { useState } from 'react'
import { useNavigate } from 'react-router-dom'

/** Add a match: pick a video, name the teams, and it's processed in the background. */
export default function Upload() {
  const nav = useNavigate()
  const [file, setFile] = useState<File | null>(null)
  const [title, setTitle] = useState('')
  const [event, setEvent] = useState('')
  const [teamA, setTeamA] = useState('')
  const [teamB, setTeamB] = useState('')
  const [pct, setPct] = useState<number | null>(null)
  const [error, setError] = useState('')

  const ready = file && teamA.trim() && teamB.trim() && pct === null
  const submit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!file || !ready) return
    setError('')
    const q = new URLSearchParams({
      filename: file.name, title: title.trim() || `${teamA.trim()} vs ${teamB.trim()}`,
      event: event.trim(), team_a: teamA.trim(), team_b: teamB.trim(),
    })
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `/api/uploads?${q}`)
    xhr.upload.onprogress = (ev) => ev.lengthComputable && setPct(ev.loaded / ev.total)
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) nav('/#matches')
      else { setPct(null); setError(JSON.parse(xhr.responseText || '{}').detail ?? `upload failed (${xhr.status})`) }
    }
    xhr.onerror = () => { setPct(null); setError('upload failed: is the backend running?') }
    setPct(0)
    xhr.send(file)
  }

  const field = 'mt-1 w-full rounded-lg border-3 border-black/20 bg-white px-3 py-2 font-bold text-brick-ink'
  return (
    <main className="mx-auto max-w-2xl px-5 py-10">
      <h1 className="title-block text-4xl">Upload a match</h1>
      <p className="mt-2 font-semibold opacity-80">
        Works best with a fixed camera behind the end line that sees the whole court. Processing runs in the
        background and takes about 3 minutes per minute of video. The match appears on the home page when it's done.
      </p>
      <form onSubmit={submit} className="brick-flat mt-6 space-y-4 p-5">
        <label className="block font-black">
          Video file
          <input type="file" accept="video/*" className={field} onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          {file && <span className="text-xs font-bold opacity-70">{file.name} · {(file.size / 1e9).toFixed(2)} GB</span>}
        </label>
        <div className="grid gap-4 sm:grid-cols-2">
          <label className="block font-black">
            <span className="flex items-center gap-2"><span className="inline-block h-3 w-3 rounded-sm bg-team-a" />Team A</span>
            <input className={field} value={teamA} onChange={(e) => setTeamA(e.target.value)} placeholder="e.g. UCSD" required />
          </label>
          <label className="block font-black">
            <span className="flex items-center gap-2"><span className="inline-block h-3 w-3 rounded-sm bg-team-b" />Team B</span>
            <input className={field} value={teamB} onChange={(e) => setTeamB(e.target.value)} placeholder="e.g. UCLA" required />
          </label>
        </div>
        <label className="block font-black">
          Title <span className="text-xs opacity-60">(optional)</span>
          <input className={field} value={title} onChange={(e) => setTitle(e.target.value)} placeholder={teamA && teamB ? `${teamA} vs ${teamB}` : 'Team A vs Team B'} />
        </label>
        <label className="block font-black">
          Event <span className="text-xs opacity-60">(optional)</span>
          <input className={field} value={event} onChange={(e) => setEvent(e.target.value)} placeholder="e.g. Conference semifinal 2026" />
        </label>
        {error && <p className="font-bold text-team-b">{error}</p>}
        {pct !== null && (
          <div>
            <div className="h-4 overflow-hidden rounded-md border-2 border-black/20 bg-white">
              <div className="h-full bg-brick-green transition-all" style={{ width: `${Math.round(pct * 100)}%` }} />
            </div>
            <p className="mt-1 text-sm font-bold">Uploading… {Math.round(pct * 100)}%. Keep this tab open until it finishes.</p>
          </div>
        )}
        <button className="btn btn-green" disabled={!ready}>⬆ Upload and analyze</button>
        <p className="text-xs font-semibold opacity-60">
          If the team colours come out swapped, fix it afterwards with <code>sideout teams --swap MATCH_ID</code>.
        </p>
      </form>
    </main>
  )
}

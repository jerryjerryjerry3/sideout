import { useEffect, useState } from 'react'
import { api, type ActionModelReport } from '../lib/api'

const GITHUB = {
  off: '', pushed: ' · saved to GitHub', unchanged: ' · nothing new to save to GitHub',
  saved: ' · saved here, but GitHub couldn’t be reached (it goes up with the next Retrain)', failed: ' · saving to GitHub failed',
}

/** What the AI has learned so far, and the Retrain button. `note` shows errors from the page around it. */
export default function TeachBox({ onRetrained, note }: { onRetrained: () => Promise<void>; note?: string }) {
  const [teach, setTeach] = useState<ActionModelReport | null>(null)
  const [training, setTraining] = useState(false)
  const [done, setDone] = useState<{ ok: boolean; text: string } | null>(null)
  useEffect(() => { api.actionModel().then(setTeach).catch(() => {}) }, [])
  const retrain = async () => {
    setTraining(true); setDone(null)
    try {
      const r = await api.trainActions()
      setTeach(r)
      await onRetrained()
      setDone({ ok: true, text: `Retrained at ${new Date().toLocaleTimeString()}${GITHUB[r.github?.state ?? 'off']}` })
    } catch (e) {
      setDone({ ok: false, text: `Retraining didn't work: ${e instanceof Error ? e.message : e}` })
    } finally { setTraining(false) }
  }
  const chip = 'tag bg-white text-brick-ink'
  return (
    <div className="flex flex-wrap items-center gap-2 rounded-lg border-2 border-black/10 p-2 text-sm font-bold">
      <span>Teach the AI:</span>
      <span className={chip}>{teach?.real_touches ?? 0} taught touches</span>
      <span className={chip}>{teach?.by_action?.dead ?? 0} dead balls</span>
      {teach?.rules_accuracy != null && <span className={chip}>rules {Math.round(teach.rules_accuracy * 100)}%</span>}
      {teach?.model_accuracy != null && <span className={chip}>learned {Math.round(teach.model_accuracy * 100)}%</span>}
      <span className={`tag text-white ${teach?.active ? 'bg-brick-green' : 'bg-team-b'}`}>{teach?.active ? 'USING LEARNED' : 'USING RULES'}</span>
      <button className="btn btn-blue ml-auto !py-1 !text-xs" disabled={training} onClick={retrain}>{training ? 'Training…' : '↻ Retrain'}</button>
      {teach?.reason && <p className="w-full text-xs font-semibold opacity-70">{teach.reason}</p>}
      {done && <p className={`w-full text-xs font-bold ${done.ok ? 'text-brick-green' : 'text-team-b'}`}>{done.ok ? '✓' : '⚠'} {done.text}</p>}
      {note && <p className="w-full text-xs font-bold text-team-b">⚠ {note}</p>}
    </div>
  )
}

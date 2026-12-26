import { useEffect, useState } from 'react'
import { Link, NavLink } from 'react-router-dom'
import { HOSTED } from '../lib/hosted'

function useTheme() {
  const [dark, setDark] = useState(() =>
    localStorage.theme ? localStorage.theme === 'dark'
      : window.matchMedia('(prefers-color-scheme: dark)').matches)
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.theme = dark ? 'dark' : 'light'
  }, [dark])
  return [dark, setDark] as const
}

/** The SIDEOUT logo: a 2×2 studded brick. */
export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" aria-hidden>
      <rect x="1" y="5" width="26" height="21" rx="4" fill="#c25e00" />
      <rect x="1" y="3" width="26" height="20" rx="4" fill="var(--color-accent)" />
      {[[8, 9], [20, 9], [8, 17], [20, 17]].map(([x, y]) => (
        <g key={`${x}${y}`}><circle cx={x} cy={y + 1} r="4" fill="#c25e00" /><circle cx={x} cy={y} r="4" fill="#ffa040" /></g>
      ))}
    </svg>
  )
}

export default function Nav() {
  const [dark, setDark] = useTheme()
  const link = ({ isActive }: { isActive: boolean }) => `btn btn-ghost !px-3 !py-1 !text-xs ${isActive ? '' : 'opacity-80'}`
  return (
    <header className="sticky top-0 z-30 border-b-4 border-black/15 bg-white/90 backdrop-blur dark:bg-[#1b2230]/90">
      <nav className="mx-auto flex h-16 max-w-7xl items-center gap-4 px-5">
        <Link to="/" className="flex items-center gap-2 text-xl font-black tracking-tight">
          <Logo /> SIDEOUT
        </Link>
        <div className="flex gap-3">
          <NavLink to="/" end className={({ isActive }) => link({ isActive })} data-on={undefined}>Matches</NavLink>
          <NavLink to="/how-it-works" className={link}>How it works</NavLink>
          {!HOSTED && <NavLink to="/train" className={link}>Train AI</NavLink>}
          {!HOSTED && <NavLink to="/upload" className={link}>Upload match</NavLink>}
        </div>
        <button onClick={() => setDark(!dark)} aria-label="Toggle theme" className="btn btn-ghost ml-auto !px-3 !py-1 !text-xs">
          {dark ? '☀ Light' : '☾ Dark'}
        </button>
      </nav>
    </header>
  )
}

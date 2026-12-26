/** Wraps the YouTube IFrame player in the few <video> members the match page uses. */
interface YTPlayer {
  getCurrentTime(): number; getPlayerState(): number; getPlaybackRate(): number
  seekTo(s: number, allowSeekAhead: boolean): void; playVideo(): void; pauseVideo(): void
  cueVideoById(o: { videoId: string; startSeconds: number }): void
  loadVideoById(o: { videoId: string; startSeconds: number }): void; destroy(): void
}
interface YTApi { Player: new (el: HTMLElement, o: object) => YTPlayer }
declare global { interface Window { YT?: YTApi; onYouTubeIframeAPIReady?: () => void } }

let loading: Promise<YTApi> | null = null
function loadApi(): Promise<YTApi> {
  return (loading ??= new Promise((resolve) => {
    window.onYouTubeIframeAPIReady = () => resolve(window.YT!)
    const s = document.createElement('script')
    s.src = 'https://www.youtube.com/iframe_api'
    document.head.append(s)
  }))
}

const PLAYING = 1, PAUSED = 2, BUFFERING = 3

export class YouTubeVideo {
  private p: YTPlayer | null = null
  private gone = false
  private target: number | null = 0     // where we asked to be, until the player gets there
  private wantPlay = false
  private raw = 0
  private at = 0
  private id: string

  constructor(host: HTMLElement, id: string) {
    this.id = id
    const el = document.createElement('div')
    host.replaceChildren(el)
    loadApi().then((YT) => {
      if (this.gone) return
      const p = new YT.Player(el, {
        videoId: id, width: '100%', height: '100%', host: 'https://www.youtube-nocookie.com',
        // muted: browsers refuse to start a video with sound from a button outside the player
        playerVars: { playsinline: 1, rel: 0, mute: 1 },
        events: {
          onReady: () => {
            this.p = p
            if (this.wantPlay) this.play()
            else if (this.target) this.currentTime = this.target
          },
        },
      })
    })
  }

  private get state() { return this.p?.getPlayerState() ?? -1 }
  get paused() { const s = this.state; return s !== PLAYING && s !== BUFFERING }

  get currentTime() {
    if (!this.p) return this.target ?? 0
    const s = this.state
    const raw = this.p.getCurrentTime() ?? 0
    const now = performance.now()
    if (this.target != null) {
      const arrived = (s === PLAYING || s === PAUSED) && Math.abs(raw - this.target) < 1.5
      // the viewer scrubbed or pressed play on the player itself
      if (!arrived && !(s === PLAYING && now - this.at > 4000)) return this.target
      this.target = null
      this.raw = raw; this.at = now
    }
    // YouTube reports time only a few times a second: run our own clock in between
    if (raw !== this.raw) { this.raw = raw; this.at = now }
    return s === PLAYING ? raw + Math.min((now - this.at) / 1000, 0.6) * this.p.getPlaybackRate() : raw
  }

  set currentTime(t: number) {
    this.target = t
    this.at = performance.now()
    if (!this.p) return
    const s = this.state
    // seeking a video that hasn't started would start it, so re-cue it instead
    if (s === PLAYING || s === PAUSED || s === BUFFERING) this.p.seekTo(t, true)
    else this.p.cueVideoById({ videoId: this.id, startSeconds: t })
  }

  play() {
    this.wantPlay = true
    const s = this.state
    // not started yet: playVideo() right after a cue gets lost, so load at the spot and play in one call
    if (s === PLAYING || s === PAUSED || s === BUFFERING) this.p?.playVideo()
    else this.p?.loadVideoById({ videoId: this.id, startSeconds: this.target ?? 0 })
    return Promise.resolve()
  }
  pause() { this.wantPlay = false; this.p?.pauseVideo() }
  destroy() { this.gone = true; this.p?.destroy() }
}

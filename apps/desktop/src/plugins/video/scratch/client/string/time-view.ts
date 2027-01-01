/** The most the timeline zooms in: 10 px a frame. */
const MAX_PPS = 240

/** How each session's timeline was zoomed and scrolled, while the app runs: a page that comes back finds it as it was. */
const memory = new Map<string, { fit: boolean; pps: number; start: number }>()

/**
 * The timeline's window on the string: `pps` pixels a second, `scroll` pixels from the string's start, over `width` pixels. It
 * fits the whole string until it is zoomed (Ctrl+wheel, the zoom bar's ends), stays fitted while rows come and go, and keeps a
 * zoom within what fits and 10 px a frame. Its changes go to its subscribers directly: the timeline moves its layers and redraws
 * its ruler without React, and draws other rows only when the window reaches them.
 */
export class TimeView {
  width = 0
  total = 0
  fit = true
  pps = 1
  scroll = 0
  private readonly sessionId: string
  /** Where a remembered zoom starts, until the track has a width to show it in. */
  private restore: number | null = null
  private readonly listeners = new Set<() => void>()

  constructor(sessionId: string) {
    this.sessionId = sessionId
    const saved = memory.get(sessionId)
    if (saved && !saved.fit) {
      this.fit = false
      this.pps = saved.pps
      this.restore = saved.start
    }
  }

  /** The seconds at the left edge, and across the width. */
  get start() { return this.scroll / this.pps }
  get span() { return this.width / this.pps }
  /** The fewest seconds the window shows. */
  get minSpan() { return this.width / this.maxPps }
  private get fitPps() { return this.width > 0 && this.total > 0 ? this.width / this.total : 1 }
  private get maxPps() { return Math.max(MAX_PPS, this.fitPps) }

  /** Where a time is across the track, and the time at a point of it. */
  x(seconds: number) { return seconds * this.pps - this.scroll }
  at(x: number) { return (x + this.scroll) / this.pps }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => { this.listeners.delete(listener) }
  }

  /** The track's width or the string's length changed; false when neither did. */
  measure(width: number, total: number): boolean {
    if (width === this.width && total === this.total) return false
    const start = this.restore ?? this.start
    this.width = width
    this.total = total
    if (width > 0 && total > 0) this.restore = null
    this.settle(start)
    return true
  }

  /** Zooms by `factor`, the time under `x` staying where it is. */
  zoomAt(factor: number, x: number) {
    if (!this.width || !this.total) return
    const at = this.at(x)
    this.pps = Math.min(this.maxPps, Math.max(this.fitPps, this.pps * factor))
    this.fit = this.pps <= this.fitPps * 1.0001
    this.settle(at - x / this.pps)
  }

  /** Shows `from` to `to` seconds across the width (the zoom bar's ends). */
  setRange(from: number, to: number) {
    if (!this.width || !this.total) return
    this.pps = Math.min(this.maxPps, this.width / Math.max(this.minSpan, to - from))
    this.fit = this.pps <= this.fitPps * 1.0001
    this.settle(from)
  }

  scrollTo(start: number) { this.settle(start) }
  scrollBy(pixels: number) { this.settle((this.scroll + pixels) / this.pps) }
  centerOn(seconds: number) { this.settle(seconds - this.span / 2) }
  fitAll() {
    this.fit = true
    this.settle(0)
  }

  /** Brings `from` to `to` seconds into a zoomed window (a row picked in the rows view). */
  reveal(from: number, to: number) {
    if (this.fit || !this.width) return
    const margin = this.span * 0.05
    if (from < this.start) this.settle(from - margin)
    else if (to > this.start + this.span) this.settle(Math.min(from - margin, to - this.span + margin))
  }

  /** Keeps a playing playhead in a zoomed window: a page on when it runs off the right edge, back when it jumped left. */
  follow(seconds: number) {
    if (this.fit || !this.width) return
    const x = this.x(seconds)
    if (x > this.width - 12 || x < 0) this.settle(seconds - this.span * 0.1)
  }

  private settle(start: number) {
    const fitPps = this.fitPps
    if (this.fit || this.pps < fitPps) {
      this.fit = true
      this.pps = fitPps
    }
    const end = Math.max(0, this.total * this.pps - this.width)
    this.scroll = Math.min(end, Math.max(0, start * this.pps))
    if (this.width > 0 && this.total > 0) memory.set(this.sessionId, { fit: this.fit, pps: this.pps, start: this.start })
    for (const listener of this.listeners) listener()
  }
}

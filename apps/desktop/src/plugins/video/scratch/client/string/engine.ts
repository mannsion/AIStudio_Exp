import { H3_FPS } from '~/lib/video/h3'
import { stringPlay } from './play'

/**
 * The string player's two <video> elements, double-buffered: one plays while the other waits on the next clip's first frame, so
 * one take cuts to the next without a gap. A continuation starts past the frames it repeats (`trim`). Times are the string's:
 * a clip sits at `start` for `length` seconds, and a row without a take is a gap the play-through skips. React says what to play
 * (`load`), whether to play and the sound; the engine reports the time and the row on screen to the play store itself, many
 * times a second while it plays, and what to show over the picture to the player (`onStatus`, only when it changes).
 */

export type PlayClip = {
  /** The row it shows; null for a stitched video (`rowAt` says which row is on screen). */
  rowId: string | null
  src: string
  poster?: string
  /** Where it plays in the string and for how long, in seconds. */
  start: number
  length: number
  /** Seconds skipped at its start: a continuation's repeated opening. */
  trim: number
  /** The file plays whole, as long as it is (a stitched video). */
  whole: boolean
}

/** What the player shows over the picture: a row without a take, a clip that would not play, waiting for data. */
export type PlayerStatus = { gap: string | null; failed: boolean; buffering: boolean }
export const IDLE: PlayerStatus = { gap: null, failed: false, buffering: false }

export type PlayerEngine = {
  load(clips: PlayClip[], rowAt: (seconds: number) => string | null, total: number): void
  setPlaying(playing: boolean): void
  setMuted(muted: boolean): void
  dispose(): void
}

/** A seek lands a quarter frame into the frame it wants (a frame's exact start may still show the one before). */
const INTO = 1 / (H3_FPS * 4)
/** The next clip takes over half a frame before this one ends, so the cut lands on time at 60 Hz. */
const LEAD = 1 / (H3_FPS * 2)
const NEAR = 1e-6

type Slot = { element: HTMLVideoElement; clip: PlayClip | null; pending: number | null }

export function createPlayerEngine(first: HTMLVideoElement, second: HTMLVideoElement, onStatus: (status: PlayerStatus) => void): PlayerEngine {
  const slots: [Slot, Slot] = [{ element: first, clip: null, pending: null }, { element: second, clip: null, pending: null }]
  let active: 0 | 1 = 0
  let clips: PlayClip[] = []
  let signature = ''
  let rowAt: (seconds: number) => string | null = () => null
  let total = 0
  let index = -1
  let time = stringPlay.time()
  let playing = false
  let muted = stringPlay.get().muted
  let frame = 0
  let seekFrame = 0
  let seekTo: number | null = null
  let status = IDLE

  const current = () => slots[active]
  const other = () => slots[active === 0 ? 1 : 0]

  const setStatus = (patch: Partial<PlayerStatus>) => {
    const next = { ...status, ...patch }
    if (next.gap === status.gap && next.failed === status.failed && next.buffering === status.buffering) return
    status = next
    onStatus(next)
  }
  const report = (seconds: number) => {
    time = seconds
    stringPlay.report(seconds)
  }

  /** Puts element `slot` on screen; the other waits, silent. */
  const reveal = (slot: 0 | 1) => {
    active = slot
    slots.forEach((item, i) => {
      item.element.style.opacity = i === slot ? '1' : '0'
      item.element.style.zIndex = i === slot ? '1' : '0'
      item.element.muted = i !== slot || muted
    })
  }

  /** Moves an element to `offset` seconds of its file: now, or once its metadata is in. */
  const position = (slot: Slot, offset: number) => {
    if (slot.element.readyState < HTMLMediaElement.HAVE_METADATA) { slot.pending = offset; return }
    slot.pending = null
    if (Math.abs(slot.element.currentTime - offset) > 0.001) slot.element.currentTime = offset
  }

  /** Puts `clip` on an element at `offset` seconds into its file (loading the file when it holds another). */
  const put = (slot: Slot, clip: PlayClip, offset: number) => {
    const same = slot.clip?.src === clip.src
    slot.clip = clip
    if (same) { position(slot, offset); return }
    slot.pending = offset
    if (clip.poster) slot.element.poster = clip.poster
    else slot.element.removeAttribute('poster')
    slot.element.src = clip.src
  }

  /** The first clip that ends after `seconds`: it holds `seconds`, or comes after rows without a take; `clips.length` past the last. */
  const locate = (seconds: number) => {
    let low = 0
    let high = clips.length
    while (low < high) {
      const middle = (low + high) >> 1
      const clip = clips[middle]!
      if (clip.start + clip.length > seconds + NEAR) high = middle
      else low = middle + 1
    }
    return low
  }

  /** Where in a clip's file a string time is (its first shown frame at the clip's start). */
  const offsetOf = (clip: PlayClip, seconds: number) => Math.max(clip.trim + INTO, clip.trim + seconds - clip.start)

  /** The clip after the one on screen waits on the other element, on its first frame. */
  const preload = () => {
    const next = clips[index + 1]
    if (!next) return
    const idle = other()
    idle.element.pause()
    put(idle, next, next.trim + INTO)
  }

  /** Shows clip `at` at string time `seconds` (taking the other element when it already holds that clip). */
  const show = (at: number, seconds: number) => {
    const clip = clips[at]!
    if (current().clip?.src !== clip.src && other().clip?.src === clip.src) {
      current().element.pause()
      reveal(active === 0 ? 1 : 0)
    }
    put(current(), clip, offsetOf(clip, seconds))
    index = at
    preload()
    stringPlay.setRow(clip.rowId ?? rowAt(seconds))
  }

  const roll = () => {
    const element = current().element
    element.muted = muted
    element.play().catch((error: unknown) => {
      // a browser that holds sound back until a click plays muted, and the mute button says so
      if (error instanceof DOMException && error.name === 'NotAllowedError' && !element.muted) {
        element.muted = true
        stringPlay.setMuted(true)
        void element.play().catch(() => undefined)
      }
    })
  }

  const halt = () => {
    playing = false
    cancelAnimationFrame(frame)
    for (const slot of slots) slot.element.pause()
    setStatus({ buffering: false })
  }

  /** The end of the string: it stops on its last frame, and the next play starts over. */
  const finish = () => {
    const last = clips[index]
    halt()
    if (last) report(last.whole ? (Number.isFinite(current().element.duration) ? current().element.duration : last.length) : last.start + last.length)
    stringPlay.pause()
  }

  /** Cuts to the next clip: the waiting element takes over at once (or the playing one loads it when it is not there yet). */
  const advance = () => {
    const next = clips[index + 1]
    if (!next) { finish(); return }
    const leaving = current()
    leaving.element.pause()
    if (other().clip?.src === next.src) reveal(active === 0 ? 1 : 0)
    else put(leaving, next, next.trim + INTO)
    index += 1
    report(next.start)
    stringPlay.setRow(next.rowId ?? rowAt(next.start))
    // a take whose file would not load (it failed while it waited) is skipped
    if (current().element.error) {
      setStatus({ failed: true })
      advance()
      return
    }
    setStatus({ failed: false, gap: null })
    roll()
    preload()
  }

  const tick = () => {
    frame = requestAnimationFrame(tick)
    const slot = current()
    const clip = slot.clip
    // a seek on its way is reported by the seek; an element still seeking says nothing true yet
    if (!clip || seekTo !== null || slot.pending !== null || slot.element.seeking) return
    const element = slot.element
    const offset = element.currentTime
    const seconds = clip.whole ? offset : clip.start + Math.min(clip.length, Math.max(0, offset - clip.trim))
    report(seconds)
    if (clip.whole) stringPlay.setRow(rowAt(seconds))
    if (!playing) return
    const end = Number.isFinite(element.duration) && element.duration > 0 ? element.duration : clip.trim + clip.length
    if (element.ended || (!clip.whole && end - offset <= LEAD)) advance()
  }

  const play = () => {
    if (!clips.length) { stringPlay.pause(); return }
    // from the start once the string was played to its end
    let seconds = time >= total - 0.05 ? 0 : time
    let at = locate(seconds)
    if (at >= clips.length) { at = 0; seconds = clips[0]!.start }
    else if (clips[at]!.start > seconds + NEAR) seconds = clips[at]!.start
    playing = true
    setStatus({ gap: null, failed: false })
    show(at, seconds)
    report(seconds)
    roll()
    cancelAnimationFrame(frame)
    frame = requestAnimationFrame(tick)
  }

  const seek = (target: number) => {
    const seconds = Math.min(Math.max(0, target), total)
    // the playhead stays where it was put unless that is past the end
    if (seconds !== target) report(seconds)
    else time = seconds
    const at = locate(seconds)
    if (at < clips.length && clips[at]!.start <= seconds + NEAR) {
      setStatus({ gap: null, failed: false })
      show(at, seconds)
      if (playing) roll()
      return
    }
    // a row without a take: playing goes on to the next take
    if (at < clips.length && playing) {
      setStatus({ gap: null, failed: false })
      show(at, clips[at]!.start)
      report(clips[at]!.start)
      roll()
      return
    }
    // past the last take (or paused there) the player says the row has none, the next take waiting behind it
    if (playing) {
      halt()
      stringPlay.pause()
    }
    if (at < clips.length) show(at, clips[at]!.start)
    setStatus({ gap: rowAt(seconds), failed: false })
    stringPlay.setRow(rowAt(seconds))
  }

  const offSeek = stringPlay.onSeek((seconds) => {
    // a scrub seeks many times a frame: the newest one is applied once a frame
    seekTo = seconds
    if (seekFrame) return
    seekFrame = requestAnimationFrame(() => {
      seekFrame = 0
      const target = seekTo
      seekTo = null
      if (target !== null) seek(target)
    })
  })

  const listeners: [HTMLVideoElement, string, () => void][] = []
  slots.forEach((slot, i) => {
    const on = (type: string, listener: () => void) => {
      slot.element.addEventListener(type, listener)
      listeners.push([slot.element, type, listener])
    }
    on('loadedmetadata', () => {
      if (slot.pending === null) return
      const offset = Math.min(slot.pending, Math.max(0, slot.element.duration - INTO))
      slot.pending = null
      slot.element.currentTime = offset
    })
    // the tick cuts before the end; a hidden page (no animation frames) cuts here
    on('ended', () => { if (playing && i === active) advance() })
    on('waiting', () => { if (playing && i === active) setStatus({ buffering: true }) })
    on('playing', () => { if (i === active) setStatus({ buffering: false, failed: false }) })
    on('error', () => {
      if (i !== active || !slot.clip) return
      setStatus({ failed: true, buffering: false })
      // a clip that cannot play is skipped
      if (playing) advance()
    })
  })
  reveal(0)

  return {
    load(next, nextRowAt, nextTotal) {
      rowAt = nextRowAt
      total = nextTotal
      const sign = next.map((clip) => `${clip.src}@${clip.start}+${clip.length}-${clip.trim}`).join('|')
      if (sign === signature) return
      signature = sign
      const shown = index >= 0 ? clips[index] : undefined
      clips = next
      const kept = shown ? clips.findIndex((clip) => clip.src === shown.src) : -1
      if (kept >= 0) {
        // the take on screen goes on, at its new place in the string
        index = kept
        const clip = clips[kept]!
        current().clip = clip
        preload()
        if (!playing && !clip.whole && current().pending === null) report(clip.start + Math.min(clip.length, Math.max(0, current().element.currentTime - clip.trim)))
        return
      }
      // what was on screen left the string (or nothing was yet): find the time again
      index = -1
      seek(time)
    },
    setPlaying(next) {
      if (next === playing) return
      if (next) play()
      else halt()
    },
    setMuted(next) {
      muted = next
      current().element.muted = next
    },
    dispose() {
      cancelAnimationFrame(frame)
      cancelAnimationFrame(seekFrame)
      offSeek()
      for (const [element, type, listener] of listeners) element.removeEventListener(type, listener)
      for (const slot of slots) {
        slot.element.pause()
        slot.element.removeAttribute('src')
        slot.element.load()
      }
    },
  }
}

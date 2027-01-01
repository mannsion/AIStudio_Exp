import { useSyncExternalStore } from 'react'
import type { SoundDialogueCue } from '../contracts/types'

/**
 * Shared client-side audio transport store for the Sound plugin.
 * One active `HTMLAudioElement` ensures playing a clip from a clip card, Bit's chat bubble,
 * the Voice Bank, or the Clip Inspector seamlessly hands off without overlapping audio.
 * Runs a `requestAnimationFrame` ticker ONLY while audio is actively playing (zero idle cost).
 */

export type AudioTrack = {
  id: string
  url: string
  label: string
  subtitle?: string
  peaks: number[]
  durationHint?: number
  downloadUrl?: string
  cues?: SoundDialogueCue[]
}

export type AudioPlayerSnapshot = {
  track: AudioTrack | null
  queue: AudioTrack[]
  playing: boolean
  loading: boolean
  currentTime: number
  duration: number
  volume: number
  muted: boolean
  rate: number
  loop: boolean
  error: string | null
}

function createAudioPlayer() {
  let audio: HTMLAudioElement | null = null
  let rafId = 0
  const listeners = new Set<() => void>()

  let state: AudioPlayerSnapshot = {
    track: null,
    queue: [],
    playing: false,
    loading: false,
    currentTime: 0,
    duration: 0,
    volume: 1,
    muted: false,
    rate: 1,
    loop: false,
    error: null,
  }

  function notify() {
    for (const listener of [...listeners]) listener()
  }

  function setState(patch: Partial<AudioPlayerSnapshot>) {
    state = { ...state, ...patch }
    notify()
  }

  function stopTick() {
    if (rafId) {
      cancelAnimationFrame(rafId)
      rafId = 0
    }
  }

  function tick() {
    if (!audio || audio.paused) {
      stopTick()
      return
    }
    const nextTime = audio.currentTime || 0
    const nextDuration = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : state.duration
    if (Math.abs(nextTime - state.currentTime) > 0.015 || nextDuration !== state.duration) {
      setState({ currentTime: nextTime, duration: nextDuration })
    }
    rafId = requestAnimationFrame(tick)
  }

  function ensureAudio(): HTMLAudioElement | null {
    if (typeof window === 'undefined') return null
    if (audio) return audio
    audio = new Audio()
    audio.preload = 'metadata'
    audio.addEventListener('loadedmetadata', () => {
      if (!audio) return
      const d = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : (state.track?.durationHint ?? 0)
      setState({ duration: d, loading: false, error: null })
    })
    audio.addEventListener('play', () => {
      setState({ playing: true, loading: false, error: null })
      stopTick()
      rafId = requestAnimationFrame(tick)
    })
    audio.addEventListener('pause', () => {
      stopTick()
      setState({ playing: false, currentTime: audio?.currentTime ?? state.currentTime })
    })
    audio.addEventListener('ended', () => {
      stopTick()
      if (state.loop && audio) {
        audio.currentTime = 0
        void audio.play().catch(() => {})
        return
      }
      setState({ playing: false, currentTime: state.duration })
    })
    audio.addEventListener('error', () => {
      stopTick()
      setState({ playing: false, loading: false, error: 'Audio could not be played.' })
    })
    return audio
  }

  function play(track: AudioTrack, queue?: AudioTrack[], seekTo?: number) {
    const el = ensureAudio()
    if (!el) return
    const same = state.track?.id === track.id && state.track?.url === track.url
    if (queue) state = { ...state, queue }
    if (same) {
      if (seekTo !== undefined) el.currentTime = Math.max(0, seekTo)
      void el.play().catch(() => setState({ playing: false, error: 'Playback was blocked by the browser.' }))
      return
    }
    el.pause()
    stopTick()
    el.src = track.url
    el.volume = state.volume
    el.muted = state.muted
    el.playbackRate = state.rate
    el.loop = state.loop
    setState({
      track,
      queue: queue ?? state.queue,
      playing: false,
      loading: true,
      currentTime: seekTo ?? 0,
      duration: track.durationHint ?? 0,
      error: null,
    })
    if (seekTo !== undefined && seekTo > 0) {
      const onLoaded = () => {
        if (audio) audio.currentTime = seekTo
        el.removeEventListener('loadedmetadata', onLoaded)
      }
      el.addEventListener('loadedmetadata', onLoaded)
    }
    void el.play().catch(() => setState({ playing: false, loading: false, error: 'Playback could not start.' }))
  }

  function pause() {
    audio?.pause()
  }

  function toggle(track?: AudioTrack, queue?: AudioTrack[]) {
    if (track) {
      if (state.track?.id === track.id && state.playing) {
        pause()
      } else {
        play(track, queue)
      }
      return
    }
    if (!state.track) return
    if (state.playing) pause()
    else play(state.track)
  }

  function seek(seconds: number) {
    const el = ensureAudio()
    if (!el || !state.track) return
    const clamped = Math.max(0, Math.min(seconds, state.duration || seconds))
    el.currentTime = clamped
    setState({ currentTime: clamped })
  }

  function seekFraction(fraction: number, track?: AudioTrack, queue?: AudioTrack[]) {
    const clamped = Math.max(0, Math.min(1, fraction))
    if (track && state.track?.id !== track.id) {
      const targetTime = (track.durationHint ?? 0) * clamped
      play(track, queue, targetTime)
      return
    }
    const dur = state.duration || track?.durationHint || 0
    if (dur > 0) seek(dur * clamped)
  }

  function step(delta: -1 | 1) {
    if (!state.track || !state.queue.length) return
    const idx = state.queue.findIndex((item) => item.id === state.track?.id)
    if (idx < 0) return
    const next = state.queue[idx + delta]
    if (next) play(next)
  }

  function setVolume(volume: number) {
    const clamped = Math.max(0, Math.min(1, volume))
    if (audio) audio.volume = clamped
    setState({ volume: clamped, muted: clamped === 0 ? true : state.muted })
  }

  function toggleMute() {
    const next = !state.muted
    if (audio) audio.muted = next
    setState({ muted: next })
  }

  function setRate(rate: number) {
    if (audio) audio.playbackRate = rate
    setState({ rate })
  }

  function toggleLoop() {
    const next = !state.loop
    if (audio) audio.loop = next
    setState({ loop: next })
  }

  function clear() {
    audio?.pause()
    stopTick()
    if (audio) audio.removeAttribute('src')
    setState({ track: null, playing: false, loading: false, currentTime: 0, duration: 0, error: null })
  }

  return {
    play,
    pause,
    toggle,
    seek,
    seekFraction,
    step,
    setVolume,
    toggleMute,
    setRate,
    toggleLoop,
    clear,
    getSnapshot: () => state,
    subscribe: (listener: () => void) => {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
  }
}

export const audioPlayer = createAudioPlayer()

export function useAudioPlayer(): AudioPlayerSnapshot {
  return useSyncExternalStore(audioPlayer.subscribe, audioPlayer.getSnapshot, audioPlayer.getSnapshot)
}

export function formatAudioTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00'
  const total = Math.floor(seconds)
  const m = Math.floor(total / 60)
  const s = total % 60
  return `${m}:${String(s).padStart(2, '0')}`
}

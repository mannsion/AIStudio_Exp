import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, ChevronLeft, ChevronRight, Clapperboard, Copy, Download, Pause, Play, Repeat, Star, StepBack, StepForward, Volume2, VolumeX } from 'lucide-react'
import { type KeyboardEvent, type ReactNode, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { markUserEdit } from '~/components/bit'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { LoadingLine } from '~/components/ui/empty-state'
import { useAction } from '~/lib/hooks/use-action'
import { clock, dateTime, errorMessage, plural } from '~/lib/format'
import { usePluginHost } from '~/lib/plugins/host/context'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import { H3_FPS } from '~/lib/video/h3'
import { mediaData, takeClip } from '~/plugins/video/scratch/contracts/storage'
import type { ScratchView } from '~/plugins/video/scratch/contracts/types'
import { takeName } from '../../domain/view'
import { scratchLibraryQuery, scratchListQuery, scratchMediaSrc, scratchTakeSrc, scratchViewQuery } from '../api'
import { scratchCalls } from '../calls'
import { clockText } from '../string/model'
import { stringPlay } from '../string/play'
import { inlinePlay } from './inline-play'

/** What the take viewer shows: a take of a session (its row's other finished takes a step away), or a stitched string. */
export type TakeViewerTarget = { kind: 'take'; sessionId: string; takeId: string } | { kind: 'stitch'; sessionId: string; mediaId: string }

const VIEWER = 'scratch-take-viewer'
const SPEEDS = [1, 0.5, 0.25, 2] as const
const ICON = 'grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 aria-pressed:bg-accent aria-pressed:text-primary'

/** The element that had the focus when a viewer opened, which gets it back when the viewer closes (the rows keep their keys). */
export function focusKeeper() {
  let opener: HTMLElement | null = null
  return {
    remember() {
      const active = typeof document === 'undefined' ? null : document.activeElement
      // a step inside a viewer (another take) keeps the first opener; a menu's item leaves with its menu
      if (active instanceof HTMLElement && !active.closest('[role="dialog"], [role="menu"]')) opener = active
    },
    restore() {
      const back = opener
      opener = null
      if (back?.isConnected && (!document.activeElement || document.activeElement === document.body)) back.focus({ preventScroll: true })
    },
  }
}

/** A large floating window's first size: most of the app's window (after that it opens where it was left). */
export function largeWindow(): { width: number; height: number } {
  if (typeof window === 'undefined') return { width: 1280, height: 800 }
  return { width: Math.round(window.innerWidth * 0.86), height: Math.round(window.innerHeight * 0.88) }
}

// the window's one target, outside React: another take opened shows in the same window
let shown: TakeViewerTarget | null = null
const listeners = new Set<() => void>()
const subscribe = (listener: () => void) => {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
function show(target: TakeViewerTarget) {
  shown = target
  for (const listener of listeners) listener()
}
const focus = focusKeeper()

/**
 * Opens a take (or a stitched string) large in a floating window that never blocks the page: one window, another take shows in
 * it. A take playing in a row and the string's player stop, so one sound plays at a time.
 */
export function openTakeViewer(host: PluginHost, target: TakeViewerTarget): void {
  inlinePlay.stop()
  if (stringPlay.get().playing) stringPlay.pause()
  focus.remember()
  show(target)
  host.windows.open({
    id: VIEWER, title: target.kind === 'take' ? 'Take' : 'Stitched string', icon: Clapperboard, group: VIEWER,
    size: largeWindow(), minSize: { width: 480, height: 320 }, content: <TakeViewer />,
  })
}

/** `openTakeViewer` for a page's components (one identity for the page's life). */
export function useOpenTakeViewer(): (target: TakeViewerTarget) => void {
  const host = usePluginHost()
  return useCallback((target: TakeViewerTarget) => openTakeViewer(host, target), [host])
}

/** Copies a file's place in the workspace; says so for a moment. */
export function CopyPath({ path, className }: { path: string; className?: string }) {
  const feedbackMs = usePolicies().ui.clipboardFeedbackMs
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    if (!copied) return
    const timer = window.setTimeout(() => setCopied(false), feedbackMs)
    return () => window.clearTimeout(timer)
  }, [copied, feedbackMs])
  return <Button type="button" size="xs" variant="outline" title={`Copy its place in the workspace: ${path}`} className={className}
    onClick={() => { void navigator.clipboard?.writeText(path).then(() => setCopied(true)).catch(() => undefined) }}>
    {copied ? <Check className="size-3" /> : <Copy className="size-3" />}{copied ? 'Copied' : 'Copy path'}
  </Button>
}

/** How the player plays, kept while the window is open (the next take plays the same way). */
type Prefs = { loop: boolean; muted: boolean; volume: number; speed: number }
type SetPrefs = (patch: Partial<Prefs>) => void

function TakeViewer() {
  const target = useSyncExternalStore(subscribe, () => shown, () => null)
  const box = useRef<HTMLDivElement>(null)
  const [prefs, setPrefs] = useState<Prefs>({ loop: true, muted: false, volume: 1, speed: 1 })
  const change = useCallback((patch: Partial<Prefs>) => setPrefs((value) => ({ ...value, ...patch })), [])
  // every open (another take, or the same one again) brings the keys to the player
  useEffect(() => {
    const id = requestAnimationFrame(() => box.current?.querySelector<HTMLElement>('[data-player]')?.focus({ preventScroll: true }))
    return () => cancelAnimationFrame(id)
  }, [target])
  // closed: the focus goes back where it was when the viewer opened
  useEffect(() => () => focus.restore(), [])
  if (!target) return null
  return <div ref={box} className="h-full min-h-0"><Session key={target.sessionId} target={target} prefs={prefs} onPrefs={change} /></div>
}

function Note({ children }: { children: ReactNode }) {
  return <div className="flex h-full items-center justify-center gap-2 p-6 text-center text-ui text-muted-foreground">{children}</div>
}

function Session({ target, prefs, onPrefs }: { target: TakeViewerTarget; prefs: Prefs; onPrefs: SetPrefs }) {
  // the session follows its events, the same query the page reads (an open page shares it)
  const query = useQuery(scratchViewQuery(target.sessionId))
  const view = query.data
  if (view === null) return <Note>This scratch was deleted.</Note>
  if (!view) return <Note>{query.error ? errorMessage(query.error) : <LoadingLine what="the scratch" />}</Note>
  return target.kind === 'take'
    ? <TakeView view={view} takeId={target.takeId} prefs={prefs} onPrefs={onPrefs} />
    : <StitchView view={view} mediaId={target.mediaId} prefs={prefs} onPrefs={onPrefs} />
}

/** Choosing a take for its row here: the user's own change, then the session and the lists read again. */
function useChoose(sessionId: string) {
  const queryClient = useQueryClient()
  const { run: act, busy, error, clear } = useAction()
  const run = useCallback((rowId: string, takeId: string) => act(async () => {
    markUserEdit()
    try { await scratchCalls.chooseTake(sessionId, rowId, takeId) } finally {
      markUserEdit()
      void queryClient.invalidateQueries({ queryKey: scratchViewQuery(sessionId).queryKey })
      void queryClient.invalidateQueries({ queryKey: scratchListQuery().queryKey })
      void queryClient.invalidateQueries({ queryKey: scratchLibraryQuery().queryKey })
    }
  }), [act, queryClient, sessionId])
  return { busy, error, clear, run }
}

/** A take large: the player, ‹ 2/3 › through its row's finished takes (↑/↓), what it is, Choose, Download and Copy path. */
function TakeView({ view, takeId, prefs, onPrefs }: { view: ScratchView; takeId: string; prefs: Prefs; onPrefs: SetPrefs }) {
  const { session } = view
  const sessionId = session.id
  const take = view.takes.find((item) => item.id === takeId) ?? null
  const rowId = take?.rowId ?? null
  const index = rowId ? session.rows.findIndex((row) => row.id === rowId) : -1
  const row = index >= 0 ? session.rows[index]! : null
  // the row's finished takes, oldest first (the order of the row's own ‹ 2/3 ›)
  const ids = useMemo(() => rowId ? view.takes.filter((item) => item.rowId === rowId && item.state === 'ready').sort((a, b) => a.number - b.number).map((item) => item.id) : [], [view.takes, rowId])
  const at = ids.indexOf(takeId)
  const choose = useChoose(sessionId)
  const step = (by: number) => {
    const next = ids[at + by]
    if (next) show({ kind: 'take', sessionId, takeId: next })
  }
  if (!take) return <Note>This take was thrown away.</Note>
  if (take.state !== 'ready') return <Note>{takeName(take)} {take.state === 'failed' ? `failed${take.error ? `: ${take.error}` : '.'}` : take.state === 'cancelled' ? 'was stopped.' : 'is still rendering.'}</Note>
  const version = take.timings.finishedAt ?? undefined
  const chosen = row?.chosenTakeId === take.id
  const name = `${row ? `Row ${index + 1} · ` : ''}${takeName(take)}`
  return <ClipPlayer key={take.id} label={name} prefs={prefs} onPrefs={onPrefs}
    src={scratchTakeSrc(sessionId, take.id, 'clip', { version })} poster={take.files.poster ? scratchTakeSrc(sessionId, take.id, 'poster', { version }) : undefined}
    onKey={(key) => {
      if (key === 'ArrowUp' || key === 'PageUp') { step(-1); return true }
      if (key === 'ArrowDown' || key === 'PageDown') { step(1); return true }
      return false
    }}>
    {choose.error ? <div className="px-2 pt-1.5"><ErrorLine variant="banner" message={choose.error} onClear={choose.clear} /></div> : null}
    <div className="flex shrink-0 flex-wrap items-center gap-x-2 gap-y-1 px-2 py-1.5 text-small">
      {ids.length > 1
        ? <span className="flex shrink-0 items-center rounded-md bg-muted/60 tabular-nums" title="This row's finished takes (↑/↓)">
          <button type="button" aria-label="The take before" disabled={at <= 0} onClick={() => step(-1)} className="grid size-6 place-items-center rounded-md hover:bg-accent disabled:opacity-40"><ChevronLeft className="size-3.5" /></button>
          <span className="px-0.5 text-[11px]">{at < 0 ? '–' : at + 1}/{ids.length}</span>
          <button type="button" aria-label="The take after" disabled={at < 0 || at >= ids.length - 1} onClick={() => step(1)} className="grid size-6 place-items-center rounded-md hover:bg-accent disabled:opacity-40"><ChevronRight className="size-3.5" /></button>
        </span>
        : null}
      <span className="shrink-0 font-medium">{name}</span>
      <span className="min-w-0 flex-1 truncate text-[11px] text-muted-foreground tabular-nums" title={take.prompt}>
        seed {take.tuning.seed} · {take.seconds === null ? '–' : clock(take.seconds)} · {take.clip.width}×{take.clip.height} · {dateTime(take.timings.finishedAt ?? take.createdAt)}
      </span>
      {row
        ? <Button size="xs" variant={chosen ? 'secondary' : 'default'} disabled={chosen || choose.busy} onClick={() => void choose.run(row.id, take.id)}
          title={chosen ? 'The take this row uses (the string, the stitch and the row below)' : 'Use this take for the row'}>
          <Star className={cn('size-3', chosen && 'fill-amber-400 text-amber-400')} />{chosen ? 'Chosen' : 'Choose'}
        </Button>
        : null}
      <Button asChild size="xs" variant="outline"><a href={scratchTakeSrc(sessionId, take.id, 'clip', { download: true })} download title="Download the clip (MP4 with its sound)"><Download className="size-3" />Download</a></Button>
      <CopyPath path={takeClip(sessionId, take.id)} />
    </div>
  </ClipPlayer>
}

/** A stitched string large: the player, what it joins, Download and Copy path. */
function StitchView({ view, mediaId, prefs, onPrefs }: { view: ScratchView; mediaId: string; prefs: Prefs; onPrefs: SetPrefs }) {
  const { session } = view
  const item = view.media.find((entry) => entry.id === mediaId) ?? null
  if (!item) return <Note>This stitched string was deleted.</Note>
  if (item.state !== 'ready' || !item.file) return <Note>{item.state === 'failed' ? `The stitch failed${item.error ? `: ${item.error}` : '.'}` : 'Still stitching…'}</Note>
  const joined = item.origin.by === 'stitch' ? item.origin.takes : []
  // whether it holds the very takes the rows use now
  const fresh = joined.length === session.rows.length && joined.every((takeId, at) => takeId === session.rows[at]!.chosenTakeId)
  const file = item.file
  return <ClipPlayer key={item.id} label={`${session.name}, stitched`} prefs={prefs} onPrefs={onPrefs}
    src={scratchMediaSrc(session.id, item.id)} poster={scratchMediaSrc(session.id, item.id, { thumb: true })}>
    <div className="flex shrink-0 flex-wrap items-center gap-x-2 gap-y-1 px-2 py-1.5 text-small">
      <span className="shrink-0 font-medium">{session.name} · stitched</span>
      <span className="min-w-0 flex-1 truncate text-[11px] text-muted-foreground tabular-nums">
        {plural(joined.length, 'clip')} · {file.seconds === null ? '–' : clock(file.seconds)}{file.width ? ` · ${file.width}×${file.height}` : ''} · {dateTime(item.createdAt)}
        {fresh ? '' : ' · made of takes the rows no longer use'}
      </span>
      <Button asChild size="xs" variant="outline"><a href={scratchMediaSrc(session.id, item.id, { download: true })} download title="Download the stitched string"><Download className="size-3" />Download</a></Button>
      <CopyPath path={mediaData(session.id, item.id, file.ext)} />
    </div>
  </ClipPlayer>
}

/**
 * The player filling the window: the clip whole on black (a click plays or pauses, a double-click goes full screen), then play,
 * frame steps, the seek bar, the time and the frame, loop, sound and speed, and `children` under it. Keys while the window has the
 * focus: Space or K plays and pauses, ←/→ step a frame (Shift: ten), Home and End, L loops, M mutes, Escape closes the window;
 * `onKey` takes the others.
 */
function ClipPlayer({ src, poster, label, prefs, onPrefs, onKey, children }: {
  src: string
  poster?: string
  label: string
  prefs: Prefs
  onPrefs: SetPrefs
  /** A key the player does not use; true when it was used. */
  onKey?: (key: string) => boolean
  children: ReactNode
}) {
  const host = usePluginHost()
  const root = useRef<HTMLDivElement>(null)
  const video = useRef<HTMLVideoElement>(null)
  const [playing, setPlaying] = useState(false)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [failed, setFailed] = useState(false)
  const frame = Math.round(time * H3_FPS)
  const frames = Math.round(duration * H3_FPS)

  // a new clip: the keys come to the viewer (after a menu that opened it gives its focus back)
  useEffect(() => {
    setFailed(false)
    const id = requestAnimationFrame(() => root.current?.focus({ preventScroll: true }))
    return () => cancelAnimationFrame(id)
  }, [src])
  useEffect(() => {
    const element = video.current
    if (!element) return
    element.muted = prefs.muted
    element.volume = prefs.volume
    element.playbackRate = prefs.speed
  }, [prefs, src])
  // the readout follows playback smoothly (timeupdate alone is too coarse)
  useEffect(() => {
    if (!playing) return
    let id = 0
    const tick = () => { if (video.current) setTime(video.current.currentTime); id = requestAnimationFrame(tick) }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [playing])

  const toggle = () => {
    const element = video.current
    if (!element) return
    if (element.paused) void element.play().catch(() => undefined)
    else element.pause()
  }
  const seek = (seconds: number) => {
    const element = video.current
    if (!element) return
    element.currentTime = Math.min(Math.max(0, seconds), element.duration || 0)
    setTime(element.currentTime)
  }
  const step = (by: number) => {
    video.current?.pause()
    seek((video.current?.currentTime ?? 0) + by / H3_FPS)
  }
  const fullscreen = () => { void root.current?.requestFullscreen?.().catch(() => undefined) }
  const speed = () => onPrefs({ speed: SPEEDS[(SPEEDS.indexOf(prefs.speed as (typeof SPEEDS)[number]) + 1) % SPEEDS.length]! })

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    // the window is the plugin's: its content closes it
    if (event.key === 'Escape') { event.preventDefault(); host.windows.close(VIEWER); return }
    if (event.altKey || event.ctrlKey || event.metaKey) return
    const target = event.target instanceof Element ? event.target : null
    // the seek and volume bars keep their own keys, a focused button its Space and Enter
    if (target?.closest('input, textarea, select')) return
    if ((event.key === ' ' || event.key === 'Enter') && target?.closest('button, a')) return
    const keys: Record<string, () => void> = {
      ' ': toggle, k: toggle,
      ArrowLeft: () => step(event.shiftKey ? -10 : -1), ArrowRight: () => step(event.shiftKey ? 10 : 1), ',': () => step(-1), '.': () => step(1),
      Home: () => seek(0), End: () => seek(duration),
      l: () => onPrefs({ loop: !prefs.loop }), m: () => onPrefs({ muted: !prefs.muted }),
    }
    const action = keys[event.key.length === 1 ? event.key.toLowerCase() : event.key]
    if (action) { event.preventDefault(); action(); return }
    if (onKey?.(event.key)) event.preventDefault()
  }

  return <div ref={root} tabIndex={-1} role="group" data-player onKeyDown={onKeyDown} aria-label={`${label}. Space plays or pauses, the left and right arrows step one frame.`}
    className="flex h-full min-h-0 flex-col bg-popover outline-none">
    <div className="relative min-h-0 flex-1 bg-black">
      <video ref={video} src={src} poster={poster} autoPlay loop={prefs.loop} playsInline preload="auto" aria-label={label}
        onClick={toggle} onDoubleClick={fullscreen}
        onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} onError={() => setFailed(true)}
        onLoadedMetadata={(event) => {
          const element = event.currentTarget
          setDuration(element.duration)
          element.muted = prefs.muted
          element.volume = prefs.volume
          element.playbackRate = prefs.speed
        }}
        onTimeUpdate={(event) => { if (!playing) setTime(event.currentTarget.currentTime) }}
        className="absolute inset-0 size-full cursor-pointer object-contain" />
      {failed ? <p role="alert" className="absolute inset-0 grid place-items-center bg-black/70 p-4 text-center text-small text-white">This video could not be played.</p> : null}
    </div>
    <div className="flex h-10 shrink-0 items-center gap-1 border-t border-border px-2">
      <button type="button" aria-label={playing ? 'Pause' : 'Play'} title={playing ? 'Pause (Space)' : 'Play (Space)'} onClick={toggle}
        className="grid size-7 shrink-0 place-items-center rounded-full bg-primary text-primary-foreground outline-none hover:bg-primary/90 focus-visible:ring-2 focus-visible:ring-ring/60">
        {playing ? <Pause className="size-3.5 fill-current" /> : <Play className="size-3.5 translate-x-px fill-current" />}
      </button>
      <button type="button" aria-label="Previous frame" title="Previous frame (←; Shift: ten)" onClick={() => step(-1)} className={ICON}><StepBack className="size-3.5" /></button>
      <button type="button" aria-label="Next frame" title="Next frame (→; Shift: ten)" onClick={() => step(1)} className={ICON}><StepForward className="size-3.5" /></button>
      <input type="range" aria-label="Seek" min={0} max={duration || 1} step={1 / H3_FPS} value={Math.min(time, duration || 1)}
        onChange={(event) => seek(Number(event.target.value))} className="h-6 min-w-0 flex-1 accent-primary" />
      <span className="shrink-0 pl-1 text-[11px] tabular-nums">{clockText(time)}<span className="text-muted-foreground"> / {clockText(duration)}</span></span>
      <span className="w-16 shrink-0 text-right text-[10px] text-muted-foreground tabular-nums" title={`The frame, at ${H3_FPS} fps`}>f {frame}{frames ? `/${frames}` : ''}</span>
      <button type="button" aria-pressed={prefs.loop} aria-label="Loop" title="Loop (L)" onClick={() => onPrefs({ loop: !prefs.loop })} className={ICON}><Repeat className="size-3.5" /></button>
      <button type="button" aria-pressed={prefs.muted} aria-label={prefs.muted ? 'Sound on' : 'Sound off'} title={prefs.muted ? 'Sound on (M)' : 'Sound off (M)'} onClick={() => onPrefs({ muted: !prefs.muted })} className={ICON}>
        {prefs.muted || prefs.volume === 0 ? <VolumeX className="size-3.5" /> : <Volume2 className="size-3.5" />}
      </button>
      <input type="range" aria-label="Volume" min={0} max={1} step={0.05} value={prefs.muted ? 0 : prefs.volume}
        onChange={(event) => onPrefs({ volume: Number(event.target.value), muted: false })} className="h-6 w-16 shrink-0 accent-primary" />
      <button type="button" aria-label={`Speed ${prefs.speed}×`} title="Speed (click for the next)" onClick={speed}
        className="h-6 w-10 shrink-0 rounded-md text-[11px] text-muted-foreground tabular-nums outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">{prefs.speed}×</button>
    </div>
    <div className="shrink-0 border-t border-border">{children}</div>
  </div>
}

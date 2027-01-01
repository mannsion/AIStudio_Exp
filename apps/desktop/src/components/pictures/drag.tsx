import { GripVertical } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore, type DragEvent, type DragEventHandler, type ReactNode } from 'react'
import { AGENT_ATTACHMENT_MIME, encodeAgentAttachmentDrag } from '~/components/agent-chat/drag-payload'
import { decodePictureDrag, encodePictureDrag, fromElsewhere, isFileDrag, isPictureDrag, PICTURE_MIME, type OwnPictures } from '~/lib/pictures/drag'
import type { DraggedPicture } from '~/lib/pictures/types'
import { cn } from '~/lib/utils'

/**
 * The one in-app picture drag, for React (the wire format is `~/lib/pictures/drag`): sources call `startPictureDrag`
 * (or render a `PictureDragGrip`), targets use `usePictureDrop` or wrap themselves in a `PictureDropZone`, and anything
 * that wants to show drop affordances while a picture is being dragged anywhere reads `usePictureDragActive`. OS files
 * are never pictures here: a target refuses them with no highlight (only Image › Import takes them).
 */

/** How long a picture drag rests on a tree row or a tab before it opens (the one delay for all of them). */
export const PICTURE_REST_MS = 700

// The drag in progress is an external store (module-level; components subscribe with a selector, so they re-render only
// when their selected value changes). It is kept by listeners on the document, attached once, and never by the element the
// drag started from: Chromium keeps an HTML5 drag alive when its source unmounts, and then that element's dragend never
// comes. Nothing here sets state while the pointer moves: only a drag starting or ending changes it.
type DragState = { active: boolean; items: readonly DraggedPicture[] | null }
let state: DragState = { active: false, items: null }
/** The items of the latest drag, kept past a stale stop so a drag that turns out to go on gets them back. */
let held: readonly DraggedPicture[] | null = null
let starting: ReturnType<typeof setTimeout> | null = null
let watchdog: ReturnType<typeof setInterval> | null = null
let lastOver = 0
const listeners = new Set<() => void>()
/**
 * No dragover for this long means the drag is over (dragend never came). Browsers send dragover at least every 350 ms
 * (± 200) while the pointer rests, so this stays well above that; a dragover after a stop starts the drag state again.
 */
const STALE_MS = 1500

function publish(next: DragState) {
  if (next.active === state.active && next.items === state.items) return
  state = next
  for (const listener of [...listeners]) listener()
}

function setActive(next: boolean, items: readonly DraggedPicture[] | null = state.items) {
  if (starting) { clearTimeout(starting); starting = null }
  if (next) {
    lastOver = performance.now()
    watchdog ??= setInterval(() => { if (performance.now() - lastOver > STALE_MS) setActive(false) }, STALE_MS / 2)
  } else if (watchdog) { clearInterval(watchdog); watchdog = null }
  if (next && items) held = items
  publish({ active: next, items: next ? items ?? held : null })
}

/** The drag is announced one tick after it starts: changing the page inside `dragstart` makes Chromium cancel the drag. */
function announce(items?: readonly DraggedPicture[]) {
  if (items) { held = items; state = { ...state, items } }
  if (state.active || starting) return
  starting = setTimeout(() => { starting = null; setActive(true) }, 0)
}

/** A short hint, drawn straight into the page (no component state), when files are dragged over the app. */
let hint: HTMLElement | null = null
let hintTimer: ReturnType<typeof setTimeout> | null = null
function showFileHint() {
  if (!hint) {
    hint = document.createElement('div')
    hint.setAttribute('role', 'status')
    hint.textContent = 'Pictures come in through Image › Import.'
    hint.style.cssText = 'position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:2147483647;padding:6px 12px;border-radius:8px;font:500 13px sans-serif;pointer-events:none;background:var(--popover);color:var(--popover-foreground);border:1px solid var(--border);box-shadow:0 4px 12px rgb(0 0 0 / .25)'
  }
  if (!hint.isConnected) document.body.append(hint)
  if (hintTimer) clearTimeout(hintTimer)
  hintTimer = setTimeout(() => { hint?.remove(); hintTimer = null }, 1500)
}

let installed = false
function install() {
  if (installed || typeof document === 'undefined') return
  installed = true
  document.addEventListener('dragstart', (event) => { if (isPictureDrag(event)) announce() })
  document.addEventListener('dragover', (event) => {
    if (isPictureDrag(event)) {
      lastOver = performance.now()
      // a drag that went quiet long enough to be taken for over, still going: back on (a transition, never per event)
      if (!state.active && !starting) setActive(true, held)
      return
    }
    // An OS file over the app is refused everywhere except the Import zone (marked `data-file-drop`), so the browser never opens it
    if (isFileDrag(event) && !(event.target instanceof Element && event.target.closest('[data-file-drop]'))) {
      event.preventDefault()
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'none'
      showFileHint()
    }
  }, true)
  // capture: a target that stops the event still ends the drag. The end waits for the event to finish: a real drop runs
  // microtasks between listeners, so ending it here would let React re-render (an overlay that shows only during a drag
  // goes away) before the drop reaches React's handlers, whose target would then be gone and the drop lost.
  document.addEventListener('dragend', () => endSoon(), true)
  document.addEventListener('drop', (event) => {
    endSoon()
    if (isFileDrag(event) && !(event.target instanceof Element && event.target.closest('[data-file-drop]'))) { event.preventDefault(); showFileHint() }
  }, true)
  // a drag whose source unmounted gets no dragend; the pointer moving again proves it is over
  const moved = (event: MouseEvent) => { if (state.active && event.buttons === 0) setActive(false) }
  document.addEventListener('pointermove', moved, true)
  document.addEventListener('mousemove', moved, true)
  document.addEventListener('pointerdown', () => { if (state.active) setActive(false) }, true)
}

/** Ends the drag once the current event has been handled everywhere (a macrotask later). */
function endSoon() {
  setTimeout(() => setActive(false), 0)
}

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

/** Reads one part of the picture drag store; the component re-renders only when the selected value changes (return primitives or stored references). */
export function usePictureDragSelector<T>(select: (drag: { active: boolean; items: readonly DraggedPicture[] | null }) => T): T {
  return useSyncExternalStore(subscribe, () => select(state), () => select({ active: false, items: null }))
}

/** True while a picture drag is in progress anywhere in the app (document-level, so it survives its source unmounting). */
export function usePictureDragActive(): boolean {
  return usePictureDragSelector((drag) => drag.active)
}

/** What the drag in progress carries, when it started in this window (else null: only its drop can read it). */
export function pictureDragItems(): readonly DraggedPicture[] | null {
  return state.items
}

/** The pictures a drop event carries (empty when it carries none). */
export function readDroppedPictures(event: { dataTransfer: DataTransfer | null }): DraggedPicture[] {
  return event.dataTransfer ? decodePictureDrag(event.dataTransfer.getData(PICTURE_MIME)) : []
}

const THUMB = 72

/** The picture under the pointer while it drags: the first thumbnail, with a count badge for several. */
function setPictureDragImage(transfer: DataTransfer, items: readonly DraggedPicture[]) {
  const first = items[0]
  if (typeof document === 'undefined' || !transfer.setDragImage || !first?.thumbnailUrl) return
  const box = document.createElement('div')
  box.style.cssText = `position:fixed;top:-1000px;left:-1000px;width:${THUMB}px;height:${THUMB}px;pointer-events:none`
  const image = new Image()
  image.decoding = 'sync'
  image.src = first.thumbnailUrl
  image.style.cssText = `width:${THUMB}px;height:${THUMB}px;object-fit:contain;border-radius:6px;background:var(--card);border:1px solid var(--border);box-shadow:0 4px 12px rgb(0 0 0 / .3)`
  box.append(image)
  if (items.length > 1) {
    const badge = document.createElement('span')
    badge.textContent = String(items.length)
    badge.style.cssText = 'position:absolute;top:-6px;right:-6px;min-width:20px;height:20px;padding:0 5px;box-sizing:border-box;border-radius:10px;background:var(--primary);color:var(--primary-foreground);font:600 12px/20px sans-serif;text-align:center'
    box.append(badge)
  }
  document.body.append(box)
  transfer.setDragImage(box, THUMB / 2, THUMB / 2)
  setTimeout(() => box.remove(), 0)
}

/**
 * Starts the picture drag from a dragstart handler: the pictures under `PICTURE_MIME`, a text fallback, and (while sources
 * still move over) the old attachment MIME when every picture has its plugin's own attachment.
 */
export function startPictureDrag(event: DragEvent, items: DraggedPicture[]) {
  const transfer = event.dataTransfer
  if (!items.length) { event.preventDefault(); return }
  transfer.setData(PICTURE_MIME, encodePictureDrag(items))
  transfer.setData('text/plain', items.map((item) => item.label).join(', '))
  if (items.every((item) => item.attachment)) {
    try { transfer.setData(AGENT_ATTACHMENT_MIME, encodeAgentAttachmentDrag(items.map((item) => ({ ...item.attachment!, label: item.label })))) } catch { /* an attachment the registry does not know goes without it */ }
  }
  transfer.effectAllowed = 'copy'
  setPictureDragImage(transfer, items)
  install()
  announce([...items])
}

export type PictureDropOptions = {
  onDrop(items: DraggedPicture[]): void
  /** Whether this target takes these pictures (checked while the drag is over, when the source is in this window, and again on drop). */
  accept?(items: DraggedPicture[]): boolean
  /** The pictures this place already holds: they are left out of a drop, and a drop of only those is refused. */
  own?: OwnPictures | null
  disabled?: boolean
}

export type PictureDropProps = {
  onDragEnter: DragEventHandler<HTMLElement>
  onDragOver: DragEventHandler<HTMLElement>
  onDragLeave: DragEventHandler<HTMLElement>
  onDrop: DragEventHandler<HTMLElement>
}

/**
 * Makes an element take picture drags: spread `props` on it; `over` is true while one rests on it (enter and leave
 * crossings of its children are counted, so it does not flicker). An OS file drag is refused (no drop, no highlight).
 */
export function usePictureDrop({ onDrop, accept, own, disabled }: PictureDropOptions): { over: boolean; props: PictureDropProps } {
  const [over, setOver] = useState(false)
  const depth = useRef(0)
  const latest = useRef({ onDrop, accept, own })
  latest.current = { onDrop, accept, own }
  const dragging = usePictureDragActive()
  useEffect(() => { if (!dragging) { depth.current = 0; setOver(false) } }, [dragging])
  useEffect(() => { if (disabled) { depth.current = 0; setOver(false) } }, [disabled])

  const props = useMemo<PictureDropProps>(() => {
    const takes = () => {
      const { accept, own } = latest.current
      if (!state.items) return true
      const items = fromElsewhere(state.items, own)
      return items.length > 0 && (!accept || accept(items))
    }
    return {
      onDragEnter(event) {
        if (disabled || !isPictureDrag(event)) return
        event.preventDefault()
        const taken = takes()
        // the innermost zone that takes the drag keeps it: an outer zone neither counts nor highlights it
        if (taken) event.stopPropagation()
        if (depth.current++ === 0 && taken) setOver(true)
      },
      onDragOver(event) {
        if (disabled) return
        if (!isPictureDrag(event)) {
          if (isFileDrag(event)) { event.preventDefault(); event.dataTransfer.dropEffect = 'none' }
          return
        }
        if (!takes()) { event.dataTransfer.dropEffect = 'none'; return }
        event.preventDefault()
        event.stopPropagation()
        event.dataTransfer.dropEffect = 'copy'
      },
      onDragLeave(event) {
        if (disabled || !isPictureDrag(event)) return
        if (takes()) event.stopPropagation()
        depth.current = Math.max(0, depth.current - 1)
        if (depth.current === 0) setOver(false)
      },
      onDrop(event) {
        depth.current = 0
        setOver(false)
        if (disabled || !isPictureDrag(event)) return
        event.preventDefault()
        event.stopPropagation()
        const { accept, onDrop, own } = latest.current
        const items = fromElsewhere(readDroppedPictures(event), own)
        if (items.length && (!accept || accept(items))) onDrop(items)
      },
    }
  }, [disabled])
  return { over, props }
}

/**
 * For things a picture drag only passes through (a tab, a group's icon): `onRest` runs once the drag has rested on the
 * element for `PICTURE_REST_MS`; `resting` is true meanwhile (for a highlight). The element takes no drop itself.
 */
export function usePictureRest(onRest: () => void, disabled = false): { resting: boolean; props: { onDragEnter: DragEventHandler<HTMLElement>; onDragOver: DragEventHandler<HTMLElement>; onDragLeave: DragEventHandler<HTMLElement>; onDrop(): void } } {
  const [resting, setResting] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const crossings = useRef(0)
  const latest = useRef(onRest)
  latest.current = onRest
  const stop = useCallback(() => {
    crossings.current = 0
    if (timer.current) { clearTimeout(timer.current); timer.current = null }
    setResting(false)
  }, [])
  const dragging = usePictureDragActive()
  useEffect(() => { if (!dragging) stop() }, [dragging, stop])
  useEffect(() => stop, [stop])
  const props = useMemo(() => ({
    onDragEnter(event: DragEvent<HTMLElement>) {
      if (disabled || !isPictureDrag(event) || ++crossings.current > 1) return
      setResting(true)
      timer.current = setTimeout(() => { timer.current = null; latest.current() }, PICTURE_REST_MS)
    },
    onDragOver(event: DragEvent<HTMLElement>) {
      if (!disabled && isPictureDrag(event)) event.dataTransfer.dropEffect = 'none'
    },
    onDragLeave(event: DragEvent<HTMLElement>) {
      if (!disabled && isPictureDrag(event) && --crossings.current <= 0) stop()
    },
    onDrop: stop,
  }), [disabled, stop])
  return { resting, props }
}

/**
 * A wrapper that takes picture drags: while one is in progress anywhere it shows a faint outline, and while one rests on
 * it an overlay with `label`.
 */
export function PictureDropZone({ onDrop, accept, own, disabled, label, className, children }: PictureDropOptions & { label: string; className?: string; children: ReactNode }) {
  const { over, props } = usePictureDrop({ onDrop, accept, own, disabled })
  const dragging = usePictureDragActive()
  return <div {...props} className={cn('relative', dragging && !disabled && !over && 'ring-1 ring-inset ring-primary/30', className)}>
    {children}
    {over ? <div aria-hidden="true" className="pointer-events-none absolute inset-1 z-30 flex items-center justify-center rounded-lg border-2 border-dashed border-primary bg-primary/10 px-3 text-center text-small font-medium text-primary">{label}</div> : null}
  </div>
}

/** A small grip that starts the picture drag (for viewers and cards whose body does something else when clicked). */
export function PictureDragGrip({ items, className }: { items: DraggedPicture[]; className?: string }) {
  if (!items.length) return null
  const label = items.length === 1 ? 'Drag this picture' : `Drag these ${items.length} pictures`
  return <span draggable role="img" aria-label={label} title={label} onDragStart={(event) => startPictureDrag(event, items)}
    className={cn('inline-grid size-6 shrink-0 cursor-grab place-items-center rounded-md text-muted-foreground hover:bg-accent hover:text-foreground active:cursor-grabbing', className)}>
    <GripVertical className="size-4" />
  </span>
}

install()

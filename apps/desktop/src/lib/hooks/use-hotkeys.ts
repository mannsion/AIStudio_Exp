/**
 * One keyboard listener for a map of keys.
 *
 * Replaces the hand-made `addEventListener('keydown', ...)` effects (Scratchpad image grid, Bulk stack panel, Detail and Model
 * Studio session pages, inline take play, the string timeline, the settings document editor). Swap in:
 *   useHotkeys({ Escape: close, ArrowLeft: previous, 'Mod+s': save, Delete: remove }, { enabled: open })
 * Keys are `event.key` names (case-insensitive; "Space" is the space bar) with optional modifiers joined by "+": Mod (Ctrl or
 * Cmd), Ctrl, Meta, Alt, Shift. Modifiers must match exactly, so "ArrowLeft" does not fire on Ctrl+ArrowLeft and "Ctrl+z" not
 * on Ctrl+Shift+Z (Shift is ignored only for symbol keys such as "?"). The first matching entry runs; a handler calls
 * `preventDefault` itself. The listener is attached once; the latest map and options are read from refs, so a new map each
 * render costs nothing. Inputs, textareas, selects and contenteditable elements are ignored unless `ignoreInputs: false`.
 * `target` is the document (default), the window, or a ref to an element.
 */
import { type RefObject, useEffect, useRef } from 'react'

export interface Hotkey { key: string; mod: boolean; ctrl: boolean; meta: boolean; alt: boolean; shift: boolean }

const ALIASES: Record<string, string> = { space: ' ', esc: 'escape', del: 'delete', up: 'arrowup', down: 'arrowdown', left: 'arrowleft', right: 'arrowright', return: 'enter' }

/** "Mod+Enter" → its parts; the key is lower-cased. A trailing "+" key ("Ctrl++") is the plus key. */
export function parseHotkey(spec: string): Hotkey {
  const parts = spec === '+' ? ['+'] : spec.length > 1 && spec.endsWith('+') ? [...spec.slice(0, -2).split('+').filter(Boolean), '+'] : spec.split('+')
  const hotkey: Hotkey = { key: '', mod: false, ctrl: false, meta: false, alt: false, shift: false }
  for (const raw of parts) {
    const part = raw.trim().toLowerCase()
    if (part === 'mod') hotkey.mod = true
    else if (part === 'ctrl' || part === 'control') hotkey.ctrl = true
    else if (part === 'meta' || part === 'cmd' || part === 'command') hotkey.meta = true
    else if (part === 'alt' || part === 'option') hotkey.alt = true
    else if (part === 'shift') hotkey.shift = true
    else hotkey.key = ALIASES[part] ?? (raw === ' ' ? ' ' : part)
  }
  return hotkey
}

export interface KeyFacts { key: string; ctrlKey: boolean; metaKey: boolean; altKey: boolean; shiftKey: boolean }

/** Whether the key event is this hotkey, modifiers exactly. */
export function matchesHotkey(hotkey: Hotkey, event: KeyFacts): boolean {
  if (event.key.toLowerCase() !== hotkey.key) return false
  if (event.altKey !== hotkey.alt) return false
  if (hotkey.mod) { if (!(event.ctrlKey || event.metaKey) || event.ctrlKey && event.metaKey) return false }
  else if (event.ctrlKey !== hotkey.ctrl || event.metaKey !== hotkey.meta) return false
  // a symbol key ("?", "+") is typed with Shift; only letters, digits and named keys care
  const symbol = event.key.length === 1 && event.key.toLowerCase() === event.key.toUpperCase() && !/\d/.test(event.key) && event.key !== ' '
  return symbol && !hotkey.shift ? true : event.shiftKey === hotkey.shift
}

const EDITABLE = 'input, textarea, select, [contenteditable=""], [contenteditable="true"]'

export interface HotkeyOptions {
  enabled?: boolean
  /** Listen in the capture phase (before the page's own handlers). */
  capture?: boolean
  /** Ignore keys typed in inputs, textareas and contenteditable elements (default true). */
  ignoreInputs?: boolean
  target?: 'document' | 'window' | RefObject<HTMLElement | null>
}

type Handlers = Record<string, (event: KeyboardEvent) => void>

export function useHotkeys(map: Handlers, options: HotkeyOptions = {}): void {
  const { enabled = true, capture = false, target = 'document' } = options
  const latest = useRef({ map, ignoreInputs: options.ignoreInputs ?? true })
  latest.current = { map, ignoreInputs: options.ignoreInputs ?? true }
  // parsed once per distinct spec text
  const parsed = useRef(new Map<string, Hotkey>())

  useEffect(() => {
    if (!enabled) return
    const element: EventTarget | null = target === 'document' ? document : target === 'window' ? window : target.current
    if (!element) return
    const onKeyDown = (event: Event) => {
      const key = event as KeyboardEvent
      if (key.defaultPrevented || key.isComposing) return
      const { map: current, ignoreInputs } = latest.current
      if (ignoreInputs && key.target instanceof Element && key.target.closest(EDITABLE)) return
      for (const spec in current) {
        let hotkey = parsed.current.get(spec)
        if (!hotkey) { hotkey = parseHotkey(spec); parsed.current.set(spec, hotkey) }
        if (matchesHotkey(hotkey, key)) { current[spec]!(key); return }
      }
    }
    element.addEventListener('keydown', onKeyDown, capture)
    return () => element.removeEventListener('keydown', onKeyDown, capture)
  }, [enabled, capture, target])
}

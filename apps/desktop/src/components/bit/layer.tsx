import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { Button } from '~/components/ui/button'
import { usePolicies } from '~/lib/policies/context'
import type { BitAdapter } from './adapter'
import { Bit, type BitState } from './avatar'
import { BubbleStack, useBubbles } from './bubbles'
import type { ToolEntry } from './choreography'
import { Director } from './director'
import type { GearId } from './gear'
import { COOLDOWN_MS, type GuardEvent, type GuardState, guardReduce, type Held, IDLE, keepLine, opensQuestion, PHRASES, type Probe, STOP_WAIT_MS } from './guard'
import type { HatId } from './hats'
import { prefersReducedMotion } from './motion'
import { type BubblePlace, samePlace } from './place'
import { PresencePlayer } from './player'
import type { Beat, Stage } from './stage'
import { DOCK_EVENT, SAY_EVENT } from './switch'

export type PresenceLayerProps<S, B extends Beat<S>> = {
  /** the plugin's adapter: the targets' attribute, how beats and tool calls are acted out, the lock's words, Bit's hat */
  adapter: BitAdapter<S, B>
  /** the staged state Bit acts on (`useStage`); null until it has loaded */
  stage: Stage<S, B> | null
  /** the live turn's tool calls (`useToolEntries`); null until they have loaded */
  entries: ToolEntry[] | null
  /** false = the avatar is switched off: nothing plays and the view is not locked */
  enabled: boolean
  /** whether the agent's turn runs: the view is locked while it does */
  turnRunning: boolean
  /** whether the agent's longer task is under way (a search), between its calls too: the lock's question then says what a
   * change would spoil */
  task?: boolean
  /** animation speed multiplier (1 = normal) */
  speed?: number
  /** stops the agent's turn (not the plugin's own job queue) */
  onStopAgent: () => Promise<unknown> | void
}

/** What the layer keeps of an interaction it holds: the element (or the key) to replay and where it happened. */
type HeldData = { ref: number; el: Element | null; key: { key: string; code: string; shiftKey: boolean; altKey: boolean; ctrlKey: boolean; metaKey: boolean } | null }

const EDITABLE = 'input, textarea, select, [contenteditable="true"]'
/** Controls that are dragged, not clicked (the adapter may name more). */
const DRAGGY = '[role="slider"], [draggable="true"]'
/** What stays free while the view is locked (the adapter may name more). */
// moving around never waits for Bit: tabs, folds (a disclosure, not a menu that opens edits) and playing media
const FREE = 'video, audio, [data-bit-free], [role="tab"], [aria-expanded]:not([aria-haspopup]), summary'
/** What Bit never stands on: what stays free for the user while he works, and anything marked `data-bit-keepout` (his switch). */
const KEEPOUT = '[data-bit-keepout]'
const SCROLL_KEYS = new Set(['PageUp', 'PageDown', 'Home', 'End', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'])
/** Keys that only move around (focus, closing a popup), never held. */
const MOVE_KEYS = new Set(['Tab', 'Escape'])
/** A card whose own click only looks (selects or opens it) while its drag and the controls inside it change things: the click stays free, the drag is held. */
const LOOK = '[data-bit-look]'
/** Controls a click can change something with: only clicks on these are held while the view is locked; any other click only looks. */
const CONTROL = 'button, input, select, textarea, [contenteditable="true"], [role="button"], [role="slider"], [role="tab"], [role="switch"], [role="checkbox"], [role="radio"], [role="option"], [role="menuitem"], summary, label, [draggable="true"]'
const CARD_W = 320
const CARD_H = 176
/** How long the lock's pill stays up when the lock starts and when an interaction is held. */
const STRIP_MS = 5000

/** Bit and his bubbles over a view. Mount it inside the view's root (a `relative` element): it fills the root with a
 * click-through layer (Bit, his bubbles and every mark he leaves take no click), keeps him in his dock (the `BitDock` in the
 * view's toolbar, found in the root: he rests there whenever he waits, and the layer moves him with it when the view's layout
 * changes), performs the stage's beats (director.ts) the way the plugin's adapter says, beside their targets, and, while the
 * agent's turn runs, locks the view: a click on a control that changes something, a right-click or a key is held and Bit asks whether
 * to stop and hand the view over (guard.ts). Looking stays free: clicks that are not on a control (text, pictures, a card's
 * background, links to other pages), selecting text, scrolling, the view-only controls the adapter names, native video and audio
 * anything marked `data-bit-free`, and the own click of a card marked `data-bit-look` (a drag is held wherever it starts). */
export function PresenceLayer<S, B extends Beat<S>>({ adapter, stage, entries, enabled, turnRunning, task = false, speed = 1, onStopAgent }: PresenceLayerProps<S, B>) {
  const { queueMax } = usePolicies().bit
  const overlay = useRef<HTMLDivElement>(null)
  const bit = useRef<HTMLDivElement>(null)
  const card = useRef<HTMLDivElement>(null)
  const strip = useRef<HTMLDivElement>(null)
  const describe = useId()
  const [state, setState] = useState<BitState>('idle')
  const [gear, setGear] = useState<GearId | null>(null)
  const [hat, setHat] = useState<HatId | null>(adapter.hat ?? null)
  const [place, setPlace] = useState<BubblePlace>({ toward: 'left', below: false })
  const [docked, setDocked] = useState(false)
  const [reduced, setReduced] = useState(prefersReducedMotion)
  const [guard, setGuard] = useState<GuardState>(IDLE)
  const [question, setQuestion] = useState<{ text: string; left: number; top: number }>({ text: '', left: 8, top: 8 })
  const [stripOn, setStripOn] = useState(false)
  const bubbles = useBubbles()
  const locked = enabled && turnRunning && !adapter.lock.off
  const phrases = { ...PHRASES, ...adapter.lock.phrases }
  /** Controls the view keeps free while it is locked (Bit never stands on them either), and controls that are dragged rather than clicked. */
  const free = adapter.lock.free ? `${FREE}, ${adapter.lock.free}` : FREE
  const draggy = adapter.lock.drag ? `${DRAGGY}, ${adapter.lock.drag}` : DRAGGY
  const settings = useRef({ speed, queueMax, reduced, hat: adapter.hat ?? null, keepout: `${free}, ${KEEPOUT}` })
  settings.current = { speed, queueMax, reduced, hat: adapter.hat ?? null, keepout: `${free}, ${KEEPOUT}` }
  /** Where the pointer was last over the view (his bubbles keep away from it; a held key's question opens there). */
  const lastPointer = useRef<{ x: number; y: number } | null>(null)
  const callbacks = useRef({ say: bubbles.say, onStopAgent, enabled, turnRunning, entries, task, adapter, phrases })
  callbacks.current = { say: bubbles.say, onStopAgent, enabled, turnRunning, entries, task, adapter, phrases }

  useEffect(() => {
    if (typeof matchMedia !== 'function') return
    const query = matchMedia('(prefers-reduced-motion: reduce)')
    const listener = () => setReduced(query.matches)
    query.addEventListener('change', listener)
    return () => query.removeEventListener('change', listener)
  }, [])

  const player = useMemo(() => new PresencePlayer({
    root: () => overlay.current,
    bit: () => bit.current,
    attribute: adapter.attribute,
    setState, setGear, setHat, setDocked,
    setBubbles: (next) => setPlace((current) => samePlace(current, next) ? current : next),
    pointer: () => lastPointer.current,
    say: (line, lifeMs) => callbacks.current.say(line, lifeMs),
    options: () => settings.current,
  }), [adapter.attribute])

  useEffect(() => () => player.dispose(), [player])

  // Bit rests in his dock: put there as the layer comes up (or he is switched back on), and moved with it when the view's layout
  // changes (resized, scrolled, its toolbar wrapping, a dock that comes later). The pointer is followed too: his bubbles keep
  // away from it.
  useEffect(() => {
    const root = overlay.current?.parentElement
    if (!enabled || !root) return
    player.settle()
    let frame = 0
    const follow = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(() => player.redock()) }
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(follow) : null
    observer?.observe(root)
    const dock = root.querySelector('[data-bit-dock]')
    if (dock) observer?.observe(dock)
    const bar = dock?.closest('header, [role="toolbar"]')
    if (bar) observer?.observe(bar)
    // the groups between the dock and its bar: a neighbour that grows or shrinks (a meter's numbers, a breadcrumb) moves the dock
    // sideways without resizing the dock or the bar
    for (let group = dock?.parentElement ?? null; group && bar && group !== bar && bar.contains(group); group = group.parentElement) observer?.observe(group)
    const move = (event: PointerEvent) => { lastPointer.current = { x: event.clientX, y: event.clientY } }
    // the view's own words for him (`bitSay`): a bubble wherever he is
    const said = (event: Event) => {
      const detail = (event as CustomEvent<{ text?: unknown; lifeMs?: unknown }>).detail
      if (typeof detail?.text === 'string' && detail.text) callbacks.current.say(detail.text, typeof detail.lifeMs === 'number' ? detail.lifeMs : 4500)
    }
    root.addEventListener('scroll', follow, { capture: true, passive: true })
    root.addEventListener(DOCK_EVENT, follow)
    root.addEventListener(SAY_EVENT, said)
    root.addEventListener('pointermove', move, { passive: true })
    return () => {
      observer?.disconnect()
      root.removeEventListener('scroll', follow, { capture: true })
      root.removeEventListener(DOCK_EVENT, follow)
      root.removeEventListener(SAY_EVENT, said)
      root.removeEventListener('pointermove', move)
      cancelAnimationFrame(frame)
    }
  }, [enabled, player])

  // Switching the avatar off drops everything at once; the stage then shows every change without it.
  useEffect(() => { if (!enabled) { player.stop(false); setState('idle'); player.putAway(); bubbles.clear() } }, [enabled, player, bubbles.clear])

  // The director turns the stage's beats into what Bit performs; the tool calls only add what Bit says and carries.
  const director = useRef<Director<S, B> | null>(null)
  useEffect(() => {
    if (!stage) return
    const created = new Director(adapter, stage, player, { enabled: () => callbacks.current.enabled })
    director.current = created
    created.setTurn(callbacks.current.turnRunning)
    created.setTools(callbacks.current.entries)
    return () => { created.dispose(); director.current = null }
  }, [stage, player, adapter])
  useEffect(() => { director.current?.setTools(entries) }, [entries, stage])
  useEffect(() => { director.current?.setTurn(turnRunning) }, [turnRunning, stage])

  // ---- the lock ----
  const machine = useRef<GuardState>(IDLE)
  const held = useRef<HeldData | null>(null)
  const seq = useRef(0)
  const lastIntercept = useRef(0)
  const previousFocus = useRef<Element | null>(null)
  const timers = useRef(new Set<number>())
  const lockedRef = useRef(locked)
  lockedRef.current = locked
  const later = useCallback((run: () => void, ms: number) => {
    const timer = window.setTimeout(() => { timers.current.delete(timer); run() }, ms)
    timers.current.add(timer)
  }, [])
  // the pill that says the view is Bit's: up for a few seconds when the lock starts and whenever an interaction is held, never for good
  const stripTimer = useRef<number | null>(null)
  const flashStrip = useCallback(() => {
    setStripOn(true)
    if (stripTimer.current !== null) window.clearTimeout(stripTimer.current)
    stripTimer.current = window.setTimeout(() => { stripTimer.current = null; setStripOn(false) }, STRIP_MS)
  }, [])
  const selectors = useRef({ free, draggy })
  selectors.current = { free, draggy }

  const shake = useCallback((element: HTMLElement | null) => {
    if (!element || settings.current.reduced) return
    element.animate([{ translate: '0 0' }, { translate: '-6px 0' }, { translate: '6px 0' }, { translate: '-3px 0' }, { translate: '0 0' }], { duration: 280, easing: 'ease-in-out' })
  }, [])

  /** Puts the held interaction back once: a click clicks again, a field takes focus, a key is dispatched again. */
  const replay = useCallback((data: HeldData | null) => {
    if (!data) return
    if (data.key) { document.body.dispatchEvent(new KeyboardEvent('keydown', { ...data.key, bubbles: true, cancelable: true })); return }
    const element = data.el
    if (!(element instanceof HTMLElement) || !element.isConnected) return
    if (element.matches(EDITABLE) || element.closest(selectors.current.draggy)) {
      // A field or a drag cannot be replayed: it is focused and flashed, ready for the user to do it again.
      element.focus({ preventScroll: true })
      if (!settings.current.reduced) element.animate([{ opacity: 0.4 }, { opacity: 1 }], { duration: 400, easing: 'ease-out' })
      return
    }
    element.click()
  }, [])

  const sendRef = useRef<(event: GuardEvent) => void>(() => {})
  const react = useCallback((previous: GuardState, next: GuardState) => {
    if (next.phase === 'asking' || next.phase === 'cooldown') flashStrip()
    if (next.phase === 'asking' && previous.phase !== 'asking') {
      previousFocus.current = document.activeElement
      requestAnimationFrame(() => card.current?.querySelector<HTMLButtonElement>('[data-keep]')?.focus())
      return
    }
    if (next.phase === 'asking' && previous.phase === 'asking') { shake(card.current); return }
    if (next.phase === 'cooldown' && previous.phase === 'cooldown') { shake(strip.current); return }
    if (previous.phase === 'asking' && next.phase === 'cooldown') {
      held.current = null
      const focus = previousFocus.current
      if (focus instanceof HTMLElement && focus.isConnected) focus.focus({ preventScroll: true })
      void player.keepGoing(keepLine(callbacks.current.phrases.keepLines, seq.current))
      later(() => sendRef.current({ type: 'tick', now: Date.now() }), COOLDOWN_MS + 20)
      return
    }
    if (previous.phase === 'asking' && next.phase === 'stopping') {
      Promise.resolve(callbacks.current.onStopAgent()).catch(() => {})
      // the held interaction replays once the turn is over, or after a few seconds
      later(() => sendRef.current({ type: 'released' }), STOP_WAIT_MS)
      return
    }
    if (previous.phase === 'stopping' && next.phase === 'idle') {
      const data = held.current
      held.current = null
      player.giveBack(callbacks.current.phrases.stopLine)
      // after the guard let go: the view is no longer locked (the turn ended), or the replay would be held again
      later(() => replay(data), 0)
      return
    }
    if (next.phase === 'idle' && (previous.phase === 'asking' || previous.phase === 'stopping')) {
      held.current = null
      player.resume()
    }
  }, [flashStrip, later, player, replay, shake])

  const send = useCallback((event: GuardEvent) => {
    const previous = machine.current
    const next = guardReduce(previous, event)
    if (next === previous) return
    machine.current = next
    setGuard(next)
    react(previous, next)
  }, [react])
  sendRef.current = send

  // The turn ended while the question was open or the agent was stopping: the question closes (a stop replays).
  useEffect(() => {
    if (turnRunning) return
    if (guard.phase === 'stopping') send({ type: 'released' })
    else if (guard.phase === 'asking') send({ type: 'reset' })
  }, [turnRunning, guard.phase, send])

  // Opening the question: where the card goes and where Bit stands (beside the pointer, off the card), from the pointer (or the
  // focused element).
  const openAt = useCallback((x: number, y: number, topicText: string) => {
    const box = overlay.current?.getBoundingClientRect()
    const width = box?.width ?? 800, height = box?.height ?? 600
    const px = Math.min(Math.max(x - (box?.left ?? 0), 0), width), py = Math.min(Math.max(y - (box?.top ?? 0), 0), height)
    const left = px + 24 + CARD_W > width - 8 ? Math.max(8, px - 24 - CARD_W) : px + 24
    const top = Math.min(Math.max(8, py - 30), Math.max(8, height - CARD_H - 8))
    setQuestion({ text: topicText, left, top })
    void player.block(px, py, { x: left, y: top, width: Math.min(CARD_W, width - 16), height: CARD_H })
  }, [player])

  useEffect(() => {
    const scope = overlay.current?.parentElement
    if (!scope) return
    const inside = (target: EventTarget | null) => target instanceof Node && Boolean(overlay.current?.contains(target))
    // the view-only controls stay free: playing, opening, folding, switching tabs, and a looking card's own click (not a control inside it)
    const loose = (target: EventTarget | null) => {
      if (!(target instanceof Element)) return false
      const card = target.closest(LOOK)
      if (card && target.closest(CONTROL) === card) return true
      return Boolean(target.closest(selectors.current.free))
    }
    const scrollbar = (event: PointerEvent | MouseEvent) => {
      const target = event.target
      if (!(target instanceof HTMLElement)) return false
      const box = target.getBoundingClientRect()
      return (target.scrollHeight > target.clientHeight && event.clientX > box.left + target.clientWidth && event.clientX <= box.right) ||
        (target.scrollWidth > target.clientWidth && event.clientY > box.top + target.clientHeight && event.clientY <= box.bottom)
    }
    const hold = (kind: Held['kind'], element: Element | null, point: { x: number; y: number }, key?: KeyboardEvent) => {
      const now = Date.now()
      const { adapter: current, task: busy, entries: calls } = callbacks.current
      const topic = current.lock.topic(element as unknown as Probe | null, key?.key)
      const ref = ++seq.current
      lastIntercept.current = now
      if (opensQuestion(machine.current, now)) {
        held.current = { ref, el: element, key: key ? { key: key.key, code: key.code, shiftKey: key.shiftKey, altKey: key.altKey, ctrlKey: key.ctrlKey, metaKey: key.metaKey } : null }
        openAt(point.x, point.y, current.lock.question(topic, { task: busy, calls: calls ?? [] }))
      }
      sendRef.current({ type: 'intercept', held: { ref, kind, topic }, now })
    }
    const swallow = (event: Event) => { event.preventDefault(); event.stopPropagation(); event.stopImmediatePropagation() }
    // a click that cannot change anything only looks; a right-click opens menus that do, so it is held
    const looking = (event: Event) => event.type !== 'contextmenu' && !(event.target instanceof Element && event.target.closest(CONTROL))
    const down = (event: PointerEvent) => {
      if (!lockedRef.current || !event.isTrusted || inside(event.target) || loose(event.target) || scrollbar(event) || looking(event)) return
      swallow(event)
      const element = event.target instanceof Element ? event.target : null
      hold(element?.closest(selectors.current.draggy) ? 'drag' : 'click', element, { x: event.clientX, y: event.clientY })
    }
    // the rest of a click (mouse events, the click itself) never reaches the view either
    const rest = (event: MouseEvent) => {
      if (!lockedRef.current || !event.isTrusted || inside(event.target) || loose(event.target) || scrollbar(event) || looking(event)) return
      swallow(event)
      if (event.type === 'click' && Date.now() - lastIntercept.current > 600) hold('click', event.target instanceof Element ? event.target : null, { x: event.clientX, y: event.clientY })
    }
    const key = (event: KeyboardEvent) => {
      if (!lockedRef.current || !event.isTrusted || inside(event.target) || loose(event.target)) return
      const target = event.target
      const onBody = target === document.body || target === document.documentElement
      if (!onBody && !(target instanceof Node && scope.contains(target))) return
      if (event.key === 'Escape' && machine.current.phase === 'asking') { swallow(event); sendRef.current({ type: 'keep', now: Date.now() }); return }
      if (['Shift', 'Control', 'Alt', 'Meta', 'CapsLock'].includes(event.key) || event.ctrlKey || event.metaKey || MOVE_KEYS.has(event.key)) return
      if (SCROLL_KEYS.has(event.key) && !(target instanceof Element && target.matches(EDITABLE))) return
      swallow(event)
      const focused = target instanceof HTMLElement && scope.contains(target) ? target : null
      const rect = focused?.getBoundingClientRect() ?? null
      const box = scope.getBoundingClientRect()
      const point = rect ? { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 } : lastPointer.current ?? { x: box.left + box.width / 2, y: box.top + box.height / 2 }
      // typing into a field cannot be replayed: the field is focused again instead
      hold('key', focused && focused.matches(EDITABLE) ? focused : null, point, focused?.matches(EDITABLE) ? undefined : event)
    }
    // a drag moves something (a picture into a slot, a take onto the timeline): held wherever it starts, a free control's included
    const drag = (event: DragEvent) => {
      if (!lockedRef.current || !event.isTrusted || inside(event.target)) return
      swallow(event)
      hold('drag', event.target instanceof Element ? event.target : null, { x: event.clientX, y: event.clientY })
    }
    // Inputs take no focus while the view is locked.
    const focus = (event: FocusEvent) => {
      if (!lockedRef.current || inside(event.target) || loose(event.target)) return
      if (event.target instanceof HTMLElement && event.target.matches(EDITABLE)) event.target.blur()
    }
    const mouse = ['mousedown', 'mouseup', 'click', 'dblclick', 'auxclick', 'contextmenu'] as const
    scope.addEventListener('pointerdown', down, true)
    for (const name of mouse) scope.addEventListener(name, rest as EventListener, true)
    scope.addEventListener('focusin', focus, true)
    scope.addEventListener('dragstart', drag, true)
    window.addEventListener('keydown', key, true)
    return () => {
      scope.removeEventListener('dragstart', drag, true)
      scope.removeEventListener('pointerdown', down, true)
      for (const name of mouse) scope.removeEventListener(name, rest as EventListener, true)
      scope.removeEventListener('focusin', focus, true)
      window.removeEventListener('keydown', key, true)
    }
    // `enabled`: the overlay (and so the scope) only exists while Bit is on; switched on later, the lock attaches then
  }, [openAt, enabled])

  // The lock shows: a marker on the view root (for the cursor), the pill fading in for a few seconds, inputs let go of.
  useEffect(() => {
    const scope = overlay.current?.parentElement
    if (!locked || !scope) return
    scope.setAttribute('data-bit-locked', '')
    const active = document.activeElement
    if (active instanceof HTMLElement && scope.contains(active) && active.matches(EDITABLE) && !active.closest(selectors.current.free)) active.blur()
    const frame = requestAnimationFrame(flashStrip)
    return () => {
      cancelAnimationFrame(frame); scope.removeAttribute('data-bit-locked')
      if (stripTimer.current !== null) window.clearTimeout(stripTimer.current)
      stripTimer.current = null
      setStripOn(false)
    }
  }, [locked, flashStrip])

  // Nothing is left behind when the layer goes: the question, the held interaction, the timers.
  useEffect(() => () => {
    for (const timer of timers.current) clearTimeout(timer)
    timers.current.clear()
    machine.current = IDLE
    held.current = null
  }, [])

  // The avatar went off with a question open: it closes and nothing is replayed.
  useEffect(() => { if (!enabled && machine.current.phase !== 'idle') { machine.current = IDLE; held.current = null; setGuard(IDLE) } }, [enabled])

  if (!enabled) return null
  const fast = (entries ?? []).filter((entry) => entry.running).length > 2
  return <div ref={overlay} data-bit-layer className="pointer-events-none absolute inset-0 z-40 overflow-hidden" aria-hidden={false}>
    {locked ? <style>{`[data-bit-locked] :is(button,a[href],input,select,textarea,[role=button],[role=slider],[role=tab],[role=switch],[role=checkbox],[role=option],summary,label,[draggable=true]):not([data-bit-layer] *):not(:is(${free}), :is(${free}) *){cursor:not-allowed !important}`}</style> : null}
    {locked ? <div aria-hidden className="absolute inset-0 border-2 border-primary/50 animate-pulse motion-reduce:animate-none" /> : null}
    {locked ? <div ref={strip} role="status" className={`absolute bottom-2 left-2 flex w-fit max-w-[min(28rem,calc(100%-16px))] items-center gap-2 rounded-full border border-border bg-background/95 px-3 py-1 text-small shadow-sm transition-opacity duration-300 motion-reduce:transition-none ${stripOn ? 'opacity-100' : 'opacity-0'}`}>
      <span className="shrink-0"><Bit state="idle" hat={adapter.hat ?? null} reduced size={20} /></span><span className="min-w-0">{phrases.strip}</span>
    </div> : null}
    <div ref={bit} className="absolute left-0 top-0" style={{ width: 64, height: 64, willChange: 'transform' }}>
      <div data-bit-scale style={{ transformOrigin: '50% 50%' }}>
        <div data-bit-body>
          <Bit state={state} gear={gear} hat={hat} reduced={reduced} docked={docked} size={64} />
        </div>
      </div>
      <BubbleStack items={bubbles.items} place={place} lifeMs={fast ? 2000 : 3200} />
    </div>
    {guard.phase === 'asking' ? <div ref={card} role="dialog" aria-modal="false" aria-label={phrases.label} aria-describedby={describe}
      onKeyDown={(event) => { if (event.key === 'Escape') { event.preventDefault(); send({ type: 'keep', now: Date.now() }) } }}
      className="pointer-events-auto absolute z-10 rounded-lg border border-border bg-background p-3 shadow-lg" style={{ left: question.left, top: question.top, width: CARD_W, maxWidth: 'calc(100% - 16px)' }}>
      <p id={describe} className="text-small">{question.text}</p>
      <div className="mt-2 flex flex-wrap justify-end gap-2">
        <Button size="sm" variant="outline" onClick={() => send({ type: 'stop' })}>{phrases.stop}</Button>
        <Button data-keep size="sm" onClick={() => send({ type: 'keep', now: Date.now() })}>{phrases.keep}</Button>
      </div>
    </div> : null}
  </div>
}

import type { BitState } from './avatar'
import { scoreText, type Choreography, type PresenceStep } from './choreography'
import { chip, clapBurst, crumbs, dropChip, flash, forgedChip, nudge, puff, ring, scoreBadge, scanOverlay, soundWaves, sparks, squish, stampBadge, starBurst, tossChip, trail, WAVE_MS, type Fx } from './effects'
import type { GearId } from './gear'
import type { HatId } from './hats'
import { CLAP, CLAPSTICK, GAVEL, GRIP, HIT, HOP, LEAN_IN, LEAN_OUT, NOD, PONDER, PRESS, SHOUT, SHRUG, SIT, SNAP, STAMP, STAND, TAP, TINKER, TOSS, WOBBLE, arcFrames, blastFrames, distance, landingPoints, leanFrames, zigzag, type Pt } from './motion'
import { type Approach, bodyOf, type BubblePlace, bubbleFor, cheapest, dockBubbles, dockFit, type Face, HAND, handOf, hides, inside, type Rect, shareOn, type Station, stations } from './place'

const SIZE = 64
/** A carried chip rides centred on Bit's hand, this far above it. */
const CARRY_LIFT = 6
/** Where the clapstick's free end and the megaphone's bell are while held up, where the gavel strikes, the top of his head, his
 * mouth and his thrusters, as shares of his size facing right (mirrored when he faces left). */
const STICK = { x: 0.86, y: 0.27 }
const BELL = { x: 0.94, y: 0.49 }
const STRIKE = { x: 0.92, y: 0.62 }
const CROWN = { x: 0.5, y: 0.1 }
const HEAD = { x: 0.5, y: 0.2 }
const MOUTH = { x: 0.5, y: 0.38 }
const FEET = { x: 0.5, y: 0.88 }
/** How long Bit dwells on a step, ms at normal speed. */
const DWELL: Record<PresenceStep['action'], number> = { fly: 150, drag: 300, twist: 1000, press: 650, scan: 1400, look: 800, pin: 900, judge: 0, toss: 350, cheer: 900, mint: 1300, flash: 500, shrug: 750, clap: 900, shout: 1000, stamp: 800, watch: 2600 }
const STATE: Record<PresenceStep['action'], BitState> = { fly: 'fly', drag: 'grab', twist: 'twist', press: 'press', scan: 'scan', look: 'scan', pin: 'paint', judge: 'inspect', toss: 'toss', cheer: 'cheer', mint: 'work', flash: 'press', shrug: 'confused', clap: 'clap', shout: 'shout', stamp: 'stamp', watch: 'watch' }
/** How many passes a sweeping step makes over its target. */
const SWEEP: Partial<Record<PresenceStep['action'], number>> = { scan: 3, look: 1, pin: 3 }
/** How far a flight bows sideways, as a fraction of its length. */
const BEND = 0.2
/** A twist lands its change in this many increments, so the fader visibly moves. */
const TWIST_STEPS = 5
/** How long Bit stays where his last act was before he flies home, ms at normal speed: a beat right behind keeps him out. */
const HOME_DWELL_MS = 600
/** The blast off home, ms at normal speed: a little longer for a longer way, within these. */
const HOME_MS = { min: 420, max: 600 }
/** How far the flight home bows sideways, as a fraction of its length. */
const HOME_BEND = 0.3
/** What Bit would hide standing somewhere, per sample point under his body (`clutter`): the controls the view keeps for the user
 * while he works (`keepout`) most, then any other control, a picture or video, words. */
const CONTROLS = 'button, a[href], input, select, textarea, summary, label, [contenteditable="true"], [role=button], [role=slider], [role=tab], [role=switch], [role=checkbox], [role=option], [role=menuitem], [draggable=true]'
const MEDIA = 'img, video, audio, canvas, picture'
const COST = { keepout: 6, control: 3, media: 2, words: 1 }
/** A view's dock slot, the toolbar it sits in (he never stands on that), and the corner slot he takes in a view without one. */
const DOCK = '[data-bit-dock]'
const BAR = 'header, [role="toolbar"]'
const CORNER = { size: 32, inset: 8 }

export type PlayerHooks = {
  /** the overlay Bit moves in (absolute, inside the view root) */
  root: () => HTMLElement | null
  /** the element that carries Bit: the player moves it (transform), sizes and turns him on its `[data-bit-scale]` wrapper and
   * leans and hops him on its `[data-bit-body]` */
  bit: () => HTMLElement | null
  /** the attribute the view's targets carry (`data-forge`) */
  attribute: string
  setState: (state: BitState) => void
  setGear: (gear: GearId | null) => void
  setHat: (hat: HatId | null) => void
  say: (line: string, lifeMs: number) => void
  /** where his bubbles open, from where he stands */
  setBubbles: (place: BubblePlace) => void
  /** whether he rests in his dock (the avatar's docked look) */
  setDocked: (docked: boolean) => void
  /** where the pointer was last over the view (client coordinates), if anywhere: his bubbles keep away from it */
  pointer: () => Pt | null
  /** current settings, read each time so they can change live: `hat` is the view's own, `keepout` the controls he never stands
   * on (what the view keeps free for the user while he works) */
  options: () => { speed: number; queueMax: number; reduced: boolean; hat: HatId | null; keepout: string }
}

/** What Bit does between choreographies while the agent works: thinks (no tool running) or works (a long call runs), resting in
 * his dock either way, studies a target with his glasses on while the model judges it (`study`) or watches one with popcorn
 * (`watch`), beside it, or just rests. */
export type Ambient = 'think' | 'work' | 'stay' | 'study' | 'watch' | null
/** What an ambient is about: the target studied or watched (with a fallback when it is not on screen) and the hat meanwhile
 * (undefined: the view's own). */
export type AmbientFocus = { target?: string | null; fallback?: string; hat?: HatId | null }

type Located = { el: HTMLElement; at: { x: number; y: number; rect: DOMRect } }
/** A chip in Bit's hand: the element, where its top-left is and its size. */
type Carried = { element: HTMLElement; at: Pt; width: number; height: number }
/** A carried chip's part in a flight: its keyframes and where it ends up. */
type Ride = { element: HTMLElement; frames: Keyframe[]; to: Pt }

const escapeValue = (value: string) => value.replace(/["\\]/g, '\\$&')
const translate = (at: Pt) => `translate(${at.x}px,${at.y}px)`
const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), Math.max(min, max))
/** A computed transform as a matrix (null for none or one that cannot be read). */
function matrix(value: string): DOMMatrixReadOnly | null {
  if (!value || value === 'none') return null
  try { return new DOMMatrixReadOnly(value) } catch { return null }
}
/** Whether `element` holds words of its own (not just its children's). */
function ownText(element: Element): boolean {
  for (const node of element.childNodes) if (node.nodeType === Node.TEXT_NODE && node.textContent?.trim()) return true
  return false
}

/** Plays choreographies one after another over the overlay. Bit lives in his dock (the view's `[data-bit-dock]`, small, at rest)
 * and leaves it only to act: for each step he flies out beside its target (`[<attribute>="<target>"]`; beside it, never on it,
 * where he hides least of the view and nothing of its toolbar: `place.ts`), turns to face it, acts the step out (grabbing and
 * carrying, twisting, pressing, flashing, judging, sweeping a scan or brush over the target, snapping a clapperboard, calling out
 * through a megaphone, bringing a gavel down, sitting down to watch), and fires each step's `onCommit` at the exact moment its
 * change should show (the drop, the toss, the press, the stamp, the snap, each twist increment). When nothing is left he blasts
 * off home after a short dwell. It speeds up when the queue falls behind (and collapses past `queueMax`, committing what it
 * skipped), skips missing targets (committing their change), and can be paused, which sets the current choreography aside to
 * restart later. Between choreographies he rests in his dock as the agent's turn stands, or studies or watches what a question to
 * the model is about, beside it (`setAmbient`). Each choreography wears its hat, the view's own unless it says otherwise. Only
 * transforms and opacity move; every animation, element and timer it makes is tracked and cleaned up by `stop`. */
export class PresencePlayer {
  private queue: { choreography: Choreography }[] = []
  private current: { choreography: Choreography } | null = null
  private running = false
  private paused = false
  private epoch = 0
  private animations = new Set<Animation>()
  private effects = new Set<HTMLElement>()
  private timers = new Set<number>()
  private waiters = new Set<() => void>()
  private fired = new WeakSet<PresenceStep>()
  private x = 0
  private y = 0
  /** his size: 1 at work, smaller at rest in his dock (about his box's middle) */
  private scale = 1
  /** the way he faces: 1 right, -1 left (his drawing mirrored, his hand on the left) */
  private face: Face = 1
  /** at rest in his dock; on his way there */
  private docked = false
  private homing = false
  /** his flight and his resizing playing now, so a stop leaves him where he shows */
  private flight: Animation | null = null
  private sizing: Animation | null = null
  /** where he rests in a view without a dock, for the size of view it was picked for */
  private corner: { width: number; height: number; slot: Rect } | null = null
  private line: string | null = null
  private ambientMode: Ambient = null
  /** what 'study' and 'watch' look at (a target), and the ambient's hat */
  private focus: { target: string | null; fallback?: string; hat?: HatId | null } = { target: null }
  private ambientStop: (() => void) | null = null
  private blockLean: Animation | null = null
  private bow = 1
  private gear: GearId | null = null
  private hat: HatId | null | undefined = undefined
  private posed: BitState = 'idle'
  private homeTimer: number | null = null
  private fx: Fx = {
    root: () => this.hooks.root(),
    ms: (ms) => this.duration(ms),
    track: (animation) => this.track(animation),
    own: (element, lifeMs) => this.own(element, lifeMs),
  }

  constructor(private hooks: PlayerHooks) {}

  dispose() { this.stop(false) }

  enqueue(choreography: Choreography) {
    this.queue.push({ choreography })
    this.clearHome()
    // On his way home he stops where he is; whatever comes next ends the resting.
    if (this.homing) this.cancelAll()
    this.endAmbient()
    if (!this.running && !this.paused) void this.pump()
  }

  /** Drops what is queued and cancels what is playing; every change that was waiting for Bit shows now, and (`rest`) he heads home. */
  stop(rest = true) {
    const dropped = [...(this.current ? [this.current] : []), ...this.queue]
    this.queue = []
    this.current = null
    this.paused = false
    // on his way home with nothing to drop, he keeps going
    if (rest && this.homing && !dropped.length) return
    this.cancelAll()
    for (const item of dropped) this.fireAll(item.choreography)
    if (rest) this.afterIdle()
  }

  private cancelAll() {
    this.epoch++
    // he stops where he shows, mid-flight too, at the size he has then
    this.freeze()
    this.homing = false
    for (const animation of this.animations) animation.cancel()
    this.animations.clear()
    this.flight = null
    this.sizing = null
    for (const effect of this.effects) effect.remove()
    this.effects.clear()
    for (const timer of this.timers) clearTimeout(timer)
    this.timers.clear()
    for (const wake of [...this.waiters]) wake()
    this.endAmbient()
    this.blockLean = null
    this.line = null
    this.aim(0, 0)
    this.clearHome()
    const bit = this.hooks.bit(), wrapper = this.wrapper()
    if (bit) bit.style.transform = translate(this.here())
    if (wrapper) wrapper.style.transform = this.scale === 1 ? '' : `scale(${this.scale})`
  }

  /** Takes where Bit shows now (mid-flight, mid-resize) as where he is. */
  private freeze() {
    const bit = this.hooks.bit(), wrapper = this.wrapper()
    const at = bit && this.flight?.playState === 'running' ? matrix(getComputedStyle(bit).transform) : null
    if (at) { this.x = at.m41; this.y = at.m42 }
    const size = wrapper && this.sizing?.playState === 'running' ? matrix(getComputedStyle(wrapper).transform) : null
    if (size?.a) this.scale = size.a
  }

  /** Sets the current choreography aside (it restarts on `resume`); the queue stays. */
  pause() {
    if (this.paused) return
    this.paused = true
    if (this.current) { this.queue.unshift(this.current); this.current = null }
    this.cancelAll()
  }

  resume() {
    if (!this.paused) return
    this.paused = false
    if (!this.running) void this.pump()
  }

  /** What Bit does while nothing is queued. */
  setAmbient(mode: Ambient, focus: AmbientFocus = {}) {
    const target = mode === 'study' || mode === 'watch' ? focus.target ?? null : null
    const hat = mode ? focus.hat : undefined
    if (mode === this.ambientMode && target === this.focus.target && focus.fallback === this.focus.fallback && hat === this.focus.hat) return
    this.ambientMode = mode
    this.focus = { target, fallback: focus.fallback, hat }
    if (this.running || this.queue.length || this.paused) return
    this.afterIdle()
  }

  /** Puts the prop away and the view's own hat back on (the avatar was switched off). */
  putAway() {
    this.setGear(null)
    this.setHat(this.ownHat())
  }

  /** Puts Bit in his dock at once, at rest as the agent's turn stands: the layer came up, or he was switched back on. */
  settle() {
    const bit = this.hooks.bit(), spot = this.dockSpot()
    if (!bit || !spot) return
    this.clearHome()
    this.homing = false
    this.x = spot.at.x; this.y = spot.at.y
    bit.style.transform = translate(spot.at)
    this.setFace(1, false)
    this.resize(spot.scale, 0)
    this.hooks.setBubbles(spot.bubbles)
    this.markDocked(true, true)
    if (!this.running && !this.queue.length && !this.paused) this.afterIdle()
  }

  /** The view's layout changed (resized, scrolled, its dock came or moved): at rest, Bit moves with his dock. */
  redock() {
    if (!this.docked || this.homing) return
    const bit = this.hooks.bit(), spot = this.dockSpot()
    if (!bit || !spot) return
    if (spot.element && !spot.element.hasAttribute('data-bit-home')) spot.element.setAttribute('data-bit-home', '')
    if (Math.abs(spot.at.x - this.x) < 0.5 && Math.abs(spot.at.y - this.y) < 0.5 && Math.abs(spot.scale - this.scale) < 0.001) return
    this.x = spot.at.x; this.y = spot.at.y
    bit.style.transform = translate(spot.at)
    this.resize(spot.scale, 0)
    this.hooks.setBubbles(spot.bubbles)
  }

  private async pump() {
    this.running = true
    const epoch = this.epoch
    try {
      while (this.queue.length && epoch === this.epoch && !this.paused) {
        const item = this.queue.shift()!
        this.current = item
        try { await this.play(item.choreography, epoch) } finally { if (this.current === item) this.current = null }
        // Played through (or collapsed): whatever it did not show lands now. A stop or pause set it aside instead.
        if (epoch === this.epoch) this.fireAll(item.choreography)
      }
    } finally {
      this.running = false
      if (this.queue.length && !this.paused) void this.pump()
      else if (epoch === this.epoch && !this.paused) this.afterIdle()
    }
  }

  /** Nothing queued: Bit studies or watches what a question is about, beside it; else, after a short dwell (a beat right behind
   * keeps him out), he blasts off home and rests in his dock as the agent's turn stands. */
  private afterIdle() {
    const mode = this.ambientMode
    if (mode === 'study' || mode === 'watch') { this.beginAmbient(); return }
    this.endAmbient()
    if (this.docked) { this.restDocked(); return }
    // on his way already: he rests as the turn stands once he lands
    if (this.homing) return
    this.pose('idle')
    this.aim(0, 0)
    if (this.homeTimer === null) this.homeTimer = window.setTimeout(() => { this.homeTimer = null; void this.goHome() }, this.duration(HOME_DWELL_MS))
  }
  private clearHome() {
    if (this.homeTimer !== null) { clearTimeout(this.homeTimer); this.homeTimer = null }
  }
  /** The hat he rests in: the ambient's (a long call's own), else the view's. */
  private restingHat(): HatId | null { return this.ambientMode && this.focus.hat !== undefined ? this.focus.hat : this.ownHat() }

  /** At rest in his dock as the agent's turn stands: thinking it over (chin in hand, a slow sway, a tap now and then) while the
   * model works, at work (squinting, his lamp lit, the running call's hat on) while a long call runs, else resting. The avatar
   * keeps it small there: blinking, bobbing, his lamp and antenna glowing softly. */
  private restDocked() {
    this.endAmbient()
    const mode = this.ambientMode
    this.setGear(null)
    this.setHat(this.restingHat())
    this.aim(0, 0)
    this.pose(mode === 'think' ? 'think' : mode === 'work' ? 'work' : 'idle')
    if (mode !== 'think' || this.hooks.options().reduced) return
    const swing = this.move(PONDER, 2400, Infinity)
    const tap = window.setInterval(() => { this.move(TAP, 420) }, Math.max(1200, this.duration(3400)))
    this.timers.add(tap)
    this.ambientStop = () => {
      swing?.cancel()
      clearInterval(tap)
      this.timers.delete(tap)
      this.ambientStop = null
    }
  }

  /** Studies or watches what a question to the model is about, beside it, until the verdict arrives or the study ends. */
  private beginAmbient() {
    if (this.homing) this.cancelAll()
    this.endAmbient()
    this.clearHome()
    this.setHat(this.focus.hat !== undefined ? this.focus.hat : this.ownHat())
    if (this.ambientMode === 'watch') this.watchIt()
    else this.study()
  }
  private endAmbient() { this.ambientStop?.() }

  /** Studying a target while the model judges it: glasses on, beside the picture, now leaning in with a slow scan over it, now
   * chin in hand thinking it over, until the verdict arrives (the next choreography) or the study ends. */
  private study() {
    this.setGear('glasses')
    const { target, fallback } = this.focus
    const where = () => target ? this.locate({ target, fallback }, false) : null
    if (this.hooks.options().reduced) { this.pose('inspect'); return }
    let alive = true
    let lean: Animation | null = null
    const mine = new Set<number>()
    let looking = false
    const beat = () => {
      if (!alive) return
      looking = !looking
      if (looking) {
        // lean in and run the eyes over the picture, top to bottom
        this.pose('inspect')
        const found = where()
        if (found) { this.eyesOn(found.at); scanOverlay(this.fx, found.at.rect, 2, 1700) } else this.aim(0, 0.6)
        lean = this.lean()
      } else {
        // sit back, chin in hand, eyes up: thinking it over
        this.unlean(lean); lean = null
        this.pose('think')
        this.aim(-1, -1)
        this.move(PONDER, 1900)
      }
    }
    const loop = () => {
      if (!alive) return
      beat()
      const id = window.setInterval(beat, Math.max(1400, this.duration(2100)))
      mine.add(id); this.timers.add(id)
    }
    this.ambientStop = () => {
      alive = false
      for (const id of mine) { clearInterval(id); this.timers.delete(id) }
      if (lean) { lean.cancel(); lean = null }
      this.ambientStop = null
    }
    // Bit goes beside the picture first when he is not there already
    const found = where()
    const station = found ? this.station(found.at.rect) : null
    if (found && station && (this.docked || distance(station.at, this.here()) > 12)) {
      const epoch = this.epoch
      void this.goTo(station, 420, epoch, 'fly', null, found.at.rect).then(() => { if (epoch === this.epoch) loop() })
    } else loop()
  }

  /** Watching a target (a take) while the model judges it: seated beside it with popcorn, eyes on it, now and then a handful,
   * until the verdict arrives (the next choreography) or the watch ends. */
  private watchIt() {
    this.setGear('popcorn')
    const { target, fallback } = this.focus
    const found = target ? this.locate({ target, fallback }, false) : null
    if (this.hooks.options().reduced) { this.pose('watch'); return }
    let alive = true
    let sit: Animation | null = null
    const mine = new Set<number>()
    const seated = () => {
      if (!alive) return
      this.pose('watch')
      if (found) this.eyesOn(found.at)
      sit = this.sit()
      const id = window.setInterval(() => { if (alive) this.munch() }, Math.max(1800, this.duration(3600)))
      mine.add(id); this.timers.add(id)
    }
    this.ambientStop = () => {
      alive = false
      for (const id of mine) { clearInterval(id); this.timers.delete(id) }
      if (sit) { sit.cancel(); sit = null }
      this.ambientStop = null
    }
    // Bit takes a seat beside it first when he is not in it already
    const seat = found ? this.station(found.at.rect, 'seat') : null
    if (found && seat && (this.docked || distance(seat.at, this.here()) > 12)) {
      const epoch = this.epoch
      void this.goTo(seat, 440, epoch, 'fly', null, found.at.rect).then(() => { if (epoch === this.epoch) seated() })
    } else seated()
  }

  private setGear(gear: GearId | null) {
    this.gear = gear
    this.hooks.setGear(gear)
  }

  private setHat(hat: HatId | null) {
    if (hat === this.hat) return
    this.hat = hat
    this.hooks.setHat(hat)
  }
  /** The view's own hat. */
  private ownHat(): HatId | null { return this.hooks.options().hat }

  private pose(state: BitState) {
    this.posed = state
    this.hooks.setState(state)
  }

  /** The speed-up for what is queued behind the current choreography; `Infinity` when it should collapse. */
  private pace(): number {
    const { speed, queueMax } = this.hooks.options()
    if (this.queue.length >= queueMax) return Infinity
    return Math.max(0.25, speed) * (1 + this.queue.length * 0.5)
  }
  private duration(ms: number): number { const pace = this.pace(); return pace === Infinity ? 0 : ms / pace }

  /** Lands a step's change (once; a twist's increments below 1 repeat). */
  private fire(step: PresenceStep, progress = 1) {
    if (!step.onCommit || this.fired.has(step)) return
    if (progress >= 1) this.fired.add(step)
    step.onCommit(progress)
  }
  private fireAll(choreography: Choreography) { for (const step of choreography.steps) this.fire(step) }

  private async play(choreography: Choreography, epoch: number) {
    const { reduced } = this.hooks.options()
    if (choreography.gear !== undefined) this.setGear(choreography.gear)
    const hat = choreography.hat !== undefined ? choreography.hat : this.ownHat()
    this.setHat(hat)
    this.line = choreography.line
    if (reduced) { this.speak(); this.pose(choreography.state); this.fireAll(choreography); await this.wait(this.duration(600), epoch); return }
    if (!choreography.steps.length) {
      // Nothing to act out: Bit just says what he is up to, where he is (in his dock, most often).
      this.speak()
      this.pose(choreography.state)
      await this.wait(this.duration(900), epoch)
      return
    }
    for (const step of choreography.steps) {
      if (epoch !== this.epoch) return
      if (this.fired.has(step)) continue
      if (this.pace() === Infinity) break
      if (step.hat !== undefined) this.setHat(step.hat)
      await this.step(step, choreography.state, epoch)
      if (step.hat !== undefined && epoch === this.epoch) this.setHat(hat)
    }
    this.speak()
  }

  /** Bit's line, said when he arrives at the first thing he acts on so it lands with the action. */
  private speak() {
    if (!this.line) return
    this.hooks.say(this.line, Math.max(1400, this.duration(3200)))
    this.line = null
  }

  private find(id: string): HTMLElement | null {
    const root = this.hooks.root()
    return (root?.parentElement ?? document).querySelector<HTMLElement>(`[${this.hooks.attribute}="${escapeValue(id)}"]`)
  }

  /** `scroll` brings the element into view first (a step); a look that repeats (studying) never scrolls the view. */
  private locate(step: Pick<PresenceStep, 'target' | 'fallback'>, scroll = true): Located | null {
    const element = this.find(step.target) ?? (step.fallback ? this.find(step.fallback) : null)
    const at = element ? this.point(element, scroll) : null
    return element && at ? { el: element, at } : null
  }

  /** The point of `element`, in the overlay's coordinates. */
  private point(element: HTMLElement, scroll = true): { x: number; y: number; rect: DOMRect } | null {
    const root = this.hooks.root()
    if (!root) return null
    if (scroll) element.scrollIntoView?.({ block: 'nearest', inline: 'nearest' })
    const rect = element.getBoundingClientRect(), base = root.getBoundingClientRect()
    if (!rect.width && !rect.height) return null
    return { x: rect.left - base.left + rect.width / 2, y: rect.top - base.top + rect.height / 2, rect: new DOMRect(rect.left - base.left, rect.top - base.top, rect.width, rect.height) }
  }

  /** The inner box of the avatar: leans, squashes and hops go here so they never fight the flight on the outer box or his size
   * and the way he faces on the wrapper between. */
  private body(): HTMLElement | null {
    const element = this.hooks.bit()?.querySelector<HTMLElement>('[data-bit-body]')
    if (!element) return null
    element.style.transformOrigin = '50% 88%'
    return element
  }
  /** The wrapper that carries his size (a transform about his middle) and the way he faces (a mirror, the `scale` property). */
  private wrapper(): HTMLElement | null { return this.hooks.bit()?.querySelector<HTMLElement>('[data-bit-scale]') ?? null }
  private move(keyframes: Keyframe[], ms: number, iterations = 1): Animation | null {
    const body = this.body(), duration = this.duration(ms)
    if (!body || duration < 16) return null
    return this.track(body.animate(keyframes, { duration, iterations, easing: 'ease-in-out' }))
  }
  /** Plays `keyframes` on a part of the avatar (the clapstick, the arm), timed with everything else. */
  private part(selector: string, keyframes: Keyframe[], ms: number) {
    const element = this.hooks.bit()?.querySelector(selector), duration = this.duration(ms)
    if (!element || duration < 16) return
    this.track(element.animate(keyframes, { duration, easing: 'linear' }))
  }

  /** Where Bit's box is. */
  private here(): Pt { return { x: this.x, y: this.y } }
  /** A point of his drawing given as shares of his size facing right (the bell, the clapstick…), where it is now. */
  private onBit(share: Pt): Pt { return { x: this.x + SIZE * (this.face > 0 ? share.x : 1 - share.x), y: this.y + SIZE * share.y } }
  /** Where Bit's hand is. */
  private hand(): Pt { return handOf(this.here(), SIZE, this.face) }
  /** Where his thrusters are with his box at `at` at his size `scale` (he scales about his box's middle). */
  private feet(at: Pt, scale = this.scale): Pt { return { x: at.x + SIZE * FEET.x, y: at.y + SIZE / 2 + (SIZE * FEET.y - SIZE / 2) * scale } }

  /** Turns Bit's eyes toward (dx, dy) on screen; (0, 0) lets them go. */
  private aim(dx: number, dy: number) {
    const bit = this.hooks.bit()
    if (!bit) return
    if (!dx && !dy) { bit.style.removeProperty('--bit-gx'); bit.style.removeProperty('--bit-gy'); return }
    const norm = Math.hypot(dx, dy) || 1
    // his eyes are drawn facing right: mirrored, a look to the right is a look to the left
    bit.style.setProperty('--bit-gx', String((dx / norm) * 2 * this.face))
    bit.style.setProperty('--bit-gy', String((dy / norm) * 1.5))
  }
  /** Turns Bit's eyes to `at`. */
  private eyesOn(at: Pt) { this.aim(at.x - (this.x + SIZE * 0.5), at.y - (this.y + SIZE * 0.28)) }

  // ---- where Bit stands ----

  /** The overlay's box on screen. */
  private base(): DOMRect | null { return this.hooks.root()?.getBoundingClientRect() ?? null }
  private bounds(base: DOMRect | null = this.base()): { width: number; height: number } { return { width: base?.width ?? 0, height: base?.height ?? 0 } }
  /** `box` (on screen) in the overlay's coordinates. */
  private local(box: DOMRect, base: DOMRect): Rect { return { x: box.left - base.left, y: box.top - base.top, width: box.width, height: box.height } }
  /** The toolbar his dock sits in, in the overlay's coordinates; null when the view gives him no dock. */
  private bar(base: DOMRect): Rect | null {
    const bar = this.hooks.root()?.parentElement?.querySelector(DOCK)?.closest(BAR)
    return bar ? this.local(bar.getBoundingClientRect(), base) : null
  }

  /** Where Bit stands to act on `rect`: of the spots beside it (`stations`), the one that hides least of it, of the toolbar, of
   * `avoid` (the lock's question) and of the view's controls, pictures and words, the nearer the better. The plain geometry is
   * weighed first and the view sampled only while a spot can still win. */
  private station(rect: Rect, approach: Approach = 'act', avoid: readonly Rect[] = []): Station {
    const base = this.base()
    const bar = base ? this.bar(base) : null
    const here = this.here()
    const rated = stations(rect, this.bounds(base), SIZE, approach).map((station) => {
      const body = bodyOf(station.at, SIZE)
      let cost = station.bias + 30 * hides(body, rect) + 0.004 * distance(here, station.at)
      if (bar) cost += 12 * shareOn(body, bar)
      for (const area of avoid) cost += 20 * shareOn(body, area)
      return { station, body, cost }
    }).sort((a, b) => a.cost - b.cost)
    let best = rated[0], least = Infinity
    for (const item of rated) {
      if (item.cost >= least) break
      const total = item.cost + (base ? this.clutter(item.body, base) : 0)
      if (total < least) { least = total; best = item }
    }
    return best.station
  }

  /** What Bit would hide with his body over `area` (the overlay's coordinates), sampled on a grid: per point, what is under it
   * (`COST`); what is not the view's own costs nothing. */
  private clutter(area: Rect, base: DOMRect, columns = 3, rows = 4): number {
    const scope = this.hooks.root()?.parentElement
    if (!scope || typeof document.elementFromPoint !== 'function') return 0
    const { keepout } = this.hooks.options()
    let cost = 0
    for (let i = 0; i < columns; i++) {
      for (let j = 0; j < rows; j++) {
        const hit = document.elementFromPoint(base.left + area.x + (area.width * (i + 0.5)) / columns, base.top + area.y + (area.height * (j + 0.5)) / rows)
        if (!hit || !scope.contains(hit)) continue
        cost += keepout && hit.closest(keepout) ? COST.keepout : hit.closest(CONTROLS) ? COST.control : hit.closest(MEDIA) ? COST.media : ownText(hit) ? COST.words : 0
      }
    }
    return cost
  }

  /** Where his bubbles open with him at `at`: away from what he acts on (`target`), off the toolbar and away from the pointer. */
  private bubblesAt(at: Pt, target: Rect | null): BubblePlace {
    const base = this.base()
    if (!base) return { toward: 'left', below: false }
    const pointer = this.hooks.pointer()
    return bubbleFor(at, SIZE, this.bounds(base), { target, bar: this.bar(base), pointer: pointer ? { x: pointer.x - base.left, y: pointer.y - base.top } : null })
  }

  // ---- his dock ----

  /** Where Bit rests: the view's dock (`[data-bit-dock]` in its root) or, without one, a quiet corner; his box and his size
   * there, where his bubbles hang, the slot and the dock itself. */
  private dockSpot(): { at: Pt; scale: number; slot: Rect; bubbles: BubblePlace; element: Element | null } | null {
    const root = this.hooks.root(), scope = root?.parentElement
    if (!root || !scope) return null
    const base = root.getBoundingClientRect()
    const found = scope.querySelector(DOCK)
    const box = found?.getBoundingClientRect()
    // a dock that is laid out and lies over the view (its middle inside the overlay)
    const shows = box && box.width > 0 && box.height > 0 && box.left + box.width / 2 > base.left && box.left + box.width / 2 < base.right
      && box.top + box.height / 2 > base.top && box.top + box.height / 2 < base.bottom
    const element = found && shows ? found : null
    const slot = element && box ? this.local(box, base) : this.cornerSlot(base)
    const bar = element?.closest(BAR)
    const fit = dockFit(slot, SIZE)
    return { ...fit, slot, element, bubbles: dockBubbles(fit.at, SIZE, slot, this.bounds(base), bar ? this.local(bar.getBoundingClientRect(), base) : null) }
  }

  /** A corner to rest in for a view without a dock: of bottom right, top right, bottom left and top left, the first with the
   * least under it, kept while the view keeps its size. */
  private cornerSlot(base: DOMRect): Rect {
    const kept = this.corner
    if (kept && kept.width === base.width && kept.height === base.height) return kept.slot
    const { size, inset } = CORNER
    const right = Math.max(0, base.width - size - inset), bottom = Math.max(0, base.height - size - inset)
    const slots = [[right, bottom], [right, inset], [inset, bottom], [inset, inset]].map(([x, y], index) => ({ slot: { x, y, width: size, height: size }, index }))
    const slot = cheapest(slots, ({ slot, index }) => index * 0.5 + this.clutter(slot, base, 3, 3)).slot
    this.corner = { width: base.width, height: base.height, slot }
    return slot
  }

  /** Bit is at rest in his dock, or has left it: the avatar's docked look and the dock's lit floor follow. */
  private markDocked(docked: boolean, again = false) {
    if (docked === this.docked && !again) return
    this.docked = docked
    this.hooks.setDocked(docked)
    const dock = this.hooks.root()?.parentElement?.querySelector(DOCK)
    if (docked) dock?.setAttribute('data-bit-home', '')
    else dock?.removeAttribute('data-bit-home')
  }

  /** Bit grows to his full size or shrinks to his docked one (`scale`, about his middle) over `ms` at normal speed: early in a
   * flight as he takes off, late in it as he comes in to land; at once with 0 or reduced motion. */
  private resize(scale: number, ms: number, when: 'takeoff' | 'land' = 'takeoff') {
    const wrapper = this.wrapper()
    const shown = wrapper && this.sizing?.playState === 'running' ? matrix(getComputedStyle(wrapper).transform)?.a : undefined
    const from = shown || this.scale
    this.sizing?.cancel()
    this.sizing = null
    this.scale = scale
    if (!wrapper) return
    wrapper.style.transform = scale === 1 ? '' : `scale(${scale})`
    const duration = this.duration(ms)
    if (Math.abs(from - scale) < 0.001 || duration < 16 || this.hooks.options().reduced) return
    const frames: Keyframe[] = when === 'land'
      ? [{ offset: 0, transform: `scale(${from})` }, { offset: 0.45, transform: `scale(${from})`, easing: 'ease-in' }, { offset: 1, transform: `scale(${scale})` }]
      : [{ offset: 0, transform: `scale(${from})`, easing: 'ease-out' }, { offset: 0.4, transform: `scale(${scale})` }, { offset: 1, transform: `scale(${scale})` }]
    this.sizing = this.track(wrapper.animate(frames, { duration, easing: 'linear' }))
  }

  /** Turns Bit to face right (1) or left (-1: his drawing mirrored, his hand on the left): a quick turn on the spot unless `turn`
   * is false. */
  private setFace(face: Face, turn = true) {
    if (face === this.face) return
    this.face = face
    const bit = this.hooks.bit(), wrapper = this.wrapper()
    if (bit) bit.dataset.bitFace = face > 0 ? 'right' : 'left'
    if (!wrapper) return
    wrapper.style.transition = turn && !this.hooks.options().reduced ? `scale ${Math.round(Math.max(60, this.duration(200)))}ms ease-in-out` : 'none'
    wrapper.style.scale = face > 0 ? '' : '-1 1'
  }

  /** The blast off home: the prop goes away and his resting hat comes on, he crouches, the thrusters fire and he arcs fast into
   * his dock with a short trail behind him, shrinking to his docked size as he comes in to land (with reduced motion, a quick
   * plain move); there he rests as the agent's turn stands. */
  private async goHome() {
    const bit = this.hooks.bit(), spot = this.dockSpot()
    if (!bit || !spot) return
    this.clearHome()
    if (this.docked) { this.afterIdle(); return }
    this.endAmbient()
    const epoch = this.epoch
    this.setGear(null)
    this.setHat(this.restingHat())
    this.setFace(1)
    this.hooks.setBubbles(spot.bubbles)
    this.homing = true
    const from = this.here(), to = spot.at, far = distance(from, to)
    const { reduced } = this.hooks.options()
    const ms = Math.min(HOME_MS.max, Math.max(HOME_MS.min, 380 + far * 0.25))
    const duration = reduced ? 140 : this.duration(ms)
    const lift = this.feet(from)
    this.x = to.x; this.y = to.y
    bit.style.transform = translate(to)
    this.resize(spot.scale, reduced ? 0 : ms, 'land')
    if (far >= 2 && duration >= 16) {
      let flight: Animation
      if (reduced) flight = this.track(bit.animate([{ transform: translate(from) }, { transform: translate(to) }], { duration, easing: 'ease-out' }))
      else {
        this.pose('fly')
        this.aim(to.x - from.x, to.y - from.y)
        this.bow = -this.bow
        const points = landingPoints(from, to, HOME_BEND * this.bow)
        flight = this.track(bit.animate(points.map((p) => ({ offset: p.offset, transform: translate(p) })), { duration, easing: 'linear' }))
        this.move(blastFrames(from, to, this.face), ms)
        puff(this.fx, lift.x, lift.y, to.x - from.x, to.y - from.y)
        // the trail, left by his thrusters as he passes, smaller as he shrinks coming in
        const size = (at: number) => at <= 0.45 ? 1 : 1 + (spot.scale - 1) * ((at - 0.45) / 0.55)
        trail(this.fx, points.slice(1, -2).map((p) => ({ ...this.feet(p, size(p.offset)), at: p.offset })), ms)
      }
      this.flight = flight
      try { await flight.finished } catch { return }
      if (this.flight === flight) this.flight = null
    }
    if (epoch !== this.epoch) return
    this.homing = false
    this.markDocked(true)
    // the dock may have moved while he flew (the view resized): he settles where it is now
    this.redock()
    if (!reduced) ring(this.fx, new DOMRect(spot.slot.x, spot.slot.y, spot.slot.width, spot.slot.height), 420)
    // at rest as the turn stands now (or straight off to study what a question is about)
    this.afterIdle()
  }

  // ---- flights and steps ----

  /** Flies Bit to `station` on a curved arc, leaning into the turn, with a thruster puff at takeoff and landing and a small
   * overshoot before he settles; a carried chip rides in his hand. Out of his dock he grows to his full size on the way; he turns
   * to face what he acts on, and his bubbles open away from it (`target`) and from the pointer. */
  private async goTo(station: Station, ms: number, epoch: number, state: BitState, carried: Carried | null = null, target: Rect | null = null) {
    const from = this.here(), to = station.at
    const lift = this.feet(from)
    if (this.docked || this.scale !== 1) {
      this.markDocked(false)
      this.resize(1, ms, 'takeoff')
    }
    this.setFace(station.face)
    this.hooks.setBubbles(this.bubblesAt(to, target))
    this.pose(state)
    this.aim(to.x - from.x, to.y - from.y)
    this.bow = -this.bow
    const bend = BEND * this.bow
    let ride: Ride | null = null
    if (carried) {
      const end = this.chipAt(to, carried)
      ride = { element: carried.element, frames: arcFrames(carried.at, end, bend), to: end }
      carried.at = end
    }
    if (distance(from, to) > 24) {
      this.move(leanFrames(from, to, this.face), ms)
      puff(this.fx, lift.x, lift.y, to.x - from.x, to.y - from.y)
      this.after(ms * 0.9, () => { const land = this.feet(to); puff(this.fx, land.x, land.y + 2, 0, -1) })
    }
    await this.glide(from, to, ms, epoch, arcFrames(from, to, bend), ride)
  }

  /** Plays position `frames` for Bit (and the chip he carries), then leaves him standing on `to`. */
  private async glide(from: Pt, to: Pt, ms: number, epoch: number, frames: Keyframe[], ride: Ride | null) {
    const bit = this.hooks.bit()
    if (!bit) return
    this.x = to.x; this.y = to.y
    const duration = this.duration(ms)
    const settle = () => {
      bit.style.transform = translate(to)
      if (ride) ride.element.style.transform = translate(ride.to)
    }
    if (duration < 16 || (distance(from, to) < 2 && !ride)) { settle(); return }
    const options: KeyframeAnimationOptions = { duration, easing: 'linear', fill: 'forwards' }
    const flight = this.track(bit.animate(frames, options))
    this.flight = flight
    const running = [flight]
    if (ride) running.push(this.track(ride.element.animate(ride.frames, options)))
    try { await Promise.all(running.map((animation) => animation.finished)) } catch { return }
    if (epoch !== this.epoch) return
    settle()
    for (const animation of running) animation.cancel()
    if (this.flight === flight) this.flight = null
  }

  private async step(step: PresenceStep, resting: BitState, epoch: number) {
    step.onStart?.()
    const found = this.locate(step)
    // Nothing on screen to act on: the change shows without Bit.
    if (!found) { this.fire(step); return }
    const to = found.el, target = found.at
    switch (step.action) {
      case 'judge': return this.judge(step, found, epoch)
      case 'toss': return this.toss(step, found, epoch)
      case 'cheer': return this.cheer(step, found, epoch)
      case 'mint': return this.mint(step, found, epoch)
      case 'flash': return this.snap(step, found, epoch)
      case 'shrug': return this.shrug(step, found, epoch)
      case 'clap': return this.clap(step, found, epoch)
      case 'shout': return this.shout(step, found, epoch)
      case 'stamp': return this.stamp(step, found, epoch)
      case 'watch': return this.watch(step, found, epoch)
      default: break
    }
    if (step.gear !== undefined) this.setGear(step.gear)
    let carried: Carried | null = null
    if (step.action === 'drag') {
      // Pick the chip up beside the source (a shelf card; off screen, Bit brings it in from the left edge).
      const source = step.from ? this.find(step.from) : null
      const origin = source ? this.point(source) : null
      const pickup: Station = origin ? this.station(origin.rect) : { at: inside({ x: 0, y: target.y - SIZE * HAND.y }, this.bounds(), SIZE), face: 1, side: 'left', bias: 0 }
      await this.goTo(pickup, 380, epoch, 'fly', null, origin?.rect ?? null)
      if (epoch !== this.epoch) return
      this.speak()
      // Reach out and take hold: the chip leaves the shelf in his hand.
      this.pose('grab')
      carried = this.pickUp(step.label ?? '')
      if (origin) ring(this.fx, origin.rect, 320)
      this.move(GRIP, 180)
      await this.wait(this.duration(180), epoch)
    }
    if (epoch !== this.epoch) { carried?.element.remove(); return }
    await this.goTo(this.station(target.rect), step.action === 'drag' ? 560 : 440, epoch, step.action === 'drag' ? 'grab' : 'fly', carried, target.rect)
    if (epoch !== this.epoch) { carried?.element.remove(); return }
    this.speak()
    this.pose(step.action === 'fly' ? resting : STATE[step.action])
    this.eyesOn(target)
    const dwell = DWELL[step.action]
    switch (step.action) {
      case 'drag':
        // Let go: the chip hops off his hand onto the target and bounces there, the target gives a little, and the change lands.
        if (carried) dropChip(this.fx, carried.element, carried.at, this.dropAt(target.rect, carried))
        this.move(PRESS, 340)
        squish(this.fx, to, 340, 220)
        ring(this.fx, target.rect, dwell + 200)
        this.after(240, () => this.fire(step))
        break
      case 'twist':
        // The wrench turns back and forth in his hand, the fader gives with it and follows the change in small increments.
        this.move(WOBBLE, 400, 2)
        nudge(this.fx, to, dwell)
        ring(this.fx, target.rect, dwell + 200)
        for (let i = 1; i <= TWIST_STEPS; i++) this.after((dwell * i) / (TWIST_STEPS + 1), () => this.fire(step, i / TWIST_STEPS))
        break
      case 'press': {
        // Wind up, press down; the button squishes under the press, and the change lands with it.
        this.move(PRESS, dwell)
        squish(this.fx, to, dwell * 0.6, dwell * 0.5)
        this.after(dwell * 0.55, () => { const hand = this.hand(); sparks(this.fx, hand.x, hand.y, 3, 12); this.fire(step) })
        ring(this.fx, target.rect, dwell + 200)
        break
      }
      case 'scan': case 'look': case 'pin': {
        // He works it from beside it: leaning in for a scan or a look, the brush going for a pin.
        const lean = step.action === 'pin' ? null : this.lean()
        await this.sweep(step.action, target, epoch)
        if (epoch === this.epoch) this.unlean(lean)
        this.fire(step)
        return
      }
      case 'fly':
        break
    }
    await this.wait(this.duration(dwell), epoch)
    if (epoch === this.epoch) this.fire(step)
  }

  /** Sweeps the target from beside it, his eyes running along: a lens with a scan line passing over it for scan and look, a brush
   * leaving colour ticks along a zig-zag for pin. */
  private async sweep(action: 'scan' | 'look' | 'pin', target: { x: number; y: number; rect: DOMRect }, epoch: number, pass?: { rows: number; ms: number }) {
    const rows = pass?.rows ?? SWEEP[action] ?? 1, ms = pass?.ms ?? DWELL[action]
    const points = zigzag(target.rect, rows)
    points.forEach((p, i) => this.after((ms * i) / Math.max(1, points.length - 1), () => this.eyesOn(p)))
    if (action === 'pin') points.forEach((p, i) => this.after((ms * (i + 1)) / points.length, () => sparks(this.fx, p.x, p.y, 3, 10)))
    else scanOverlay(this.fx, target.rect, rows, ms)
    await this.wait(this.duration(ms), epoch)
    if (epoch === this.epoch) ring(this.fx, target.rect, 400)
  }

  /** The chip of a drag, taken in Bit's hand. */
  private pickUp(label: string): Carried | null {
    const hand = this.hand()
    const element = chip(this.fx, label, hand.x, hand.y)
    if (!element) return null
    const carried: Carried = { element, at: hand, width: element.offsetWidth, height: element.offsetHeight }
    carried.at = this.chipAt(this.here(), carried)
    element.style.transform = translate(carried.at)
    return carried
  }
  /** Where a carried chip's top-left is with his box at `at`, facing the way he faces now: centred on his hand, a little above. */
  private chipAt(at: Pt, carried: Carried): Pt {
    const hand = handOf(at, SIZE, this.face)
    return { x: hand.x - carried.width / 2, y: hand.y - carried.height / 2 - CARRY_LIFT }
  }
  /** Where a carried chip lands on `rect` (its top-left): inside it, as near his hand as it fits. */
  private dropAt(rect: Rect, carried: Carried): Pt {
    const hand = this.hand()
    const x = rect.width > carried.width + 12 ? clamp(hand.x, rect.x + carried.width / 2 + 6, rect.x + rect.width - carried.width / 2 - 6) : rect.x + rect.width / 2
    const y = rect.height > carried.height + 8 ? clamp(hand.y, rect.y + carried.height / 2 + 4, rect.y + rect.height - carried.height / 2 - 4) : rect.y + rect.height / 2
    return { x: x - carried.width / 2, y: y - carried.height / 2 }
  }

  private say(line: string) { this.hooks.say(line, Math.max(1400, this.duration(2400))) }

  /** Leans Bit in toward what he looks at and holds it until `unlean`. */
  private lean(): Animation | null {
    const body = this.body(), duration = this.duration(260)
    if (!body || duration < 16) return null
    return this.track(body.animate(LEAN_IN, { duration, easing: 'ease-out', fill: 'forwards' }))
  }
  private unlean(lean: Animation | null) {
    if (!lean) return
    this.move(LEAN_OUT, 220)
    lean.cancel()
  }

  /** Settles Bit into a seat and holds it until `stand`. */
  private sit(): Animation | null {
    const body = this.body(), duration = this.duration(260)
    if (!body || duration < 16) return null
    return this.track(body.animate(SIT, { duration, easing: 'ease-out', fill: 'forwards' }))
  }
  private stand(sit: Animation | null) {
    if (!sit) return
    this.move(STAND, 220)
    sit.cancel()
  }

  /** A handful of popcorn: the free hand goes to the mouth (the avatar's `munch`, timed by its own clock), crumbs fall, and he is
   * back to watching. */
  private munch() {
    this.pose('munch')
    const timer = window.setTimeout(() => {
      this.timers.delete(timer)
      const mouth = this.onBit(MOUTH)
      crumbs(this.fx, mouth.x, mouth.y)
      const back = window.setTimeout(() => { this.timers.delete(back); if (this.posed === 'munch') this.pose('watch') }, 520)
      this.timers.add(back)
    }, 300)
    this.timers.add(timer)
  }

  /** Judging a render: fly beside its tile, put on glasses (unless they are on already, as through a batch), lean in, sweep a
   * scan over it, think (a thought bubble with dots and a cog), pop the score onto the tile's corner and react to it. */
  private async judge(step: PresenceStep, found: Located, epoch: number) {
    const { at } = found
    const stage = step.stage ?? 'full', brief = step.brief === true
    await this.goTo(this.station(at.rect), brief ? 320 : 440, epoch, 'fly', null, at.rect)
    if (epoch !== this.epoch) return
    this.speak()
    this.eyesOn(at)
    if (this.gear !== 'glasses') {
      // Glasses slide down onto the eyes and get pushed up the bridge.
      this.setGear('glasses')
      this.pose('judge')
      await this.wait(this.duration(950), epoch)
      if (epoch !== this.epoch) return
    }
    let lean: Animation | null = null
    if (stage !== 'verdict') {
      this.pose('inspect')
      lean = this.lean()
      await this.wait(this.duration(260), epoch)
      if (epoch !== this.epoch) return
      await this.sweep('look', at, epoch, { rows: brief ? 1 : 2, ms: brief ? 800 : 1800 })
      if (epoch !== this.epoch) return
    }
    // Thinking: chin in hand, eyes up and to the left.
    this.pose('think')
    this.aim(-1, -1)
    this.move(PONDER, brief ? 600 : 1300)
    await this.wait(this.duration(brief ? 500 : stage === 'verdict' ? 800 : 1300), epoch)
    if (epoch !== this.epoch) return
    this.unlean(lean)
    if (stage === 'inspect') return
    const score = step.score ?? null
    const head = this.onBit(HEAD)
    if (score !== null) scoreBadge(this.fx, at.rect, head.x, head.y, scoreText(score), score >= 6)
    // The stamp: the tile's score shows at this moment.
    this.after(score !== null ? 260 : 0, () => this.fire(step))
    await this.react(score, undefined, epoch)
  }

  /** Bit's reaction to a verdict: a hop and "Nice" for 8 and up, a shrug and "Hmm" below 6 (or for a bad word), a nod otherwise. */
  private async react(score: number | null, good: boolean | undefined, epoch: number) {
    this.aim(0, 0.6)
    let ms = 600
    if (score !== null && score >= 8) {
      this.pose('celebrate')
      this.move(HOP, 650)
      this.after(300, () => { const crown = this.onBit(CROWN); sparks(this.fx, crown.x, crown.y, 6, 28) })
      this.say('Nice')
      ms = 650
    } else if ((score !== null && score < 6) || good === false) {
      this.pose('confused')
      this.move(SHRUG, 750)
      this.say('Hmm')
      ms = 750
    } else {
      this.pose('inspect')
      this.move(NOD, 600)
    }
    await this.wait(this.duration(ms), epoch)
  }

  /** Flicks a LoRA off the rack from beside it: a quick toss and a whoosh. */
  private async toss(step: PresenceStep, found: Located, epoch: number) {
    if (step.gear !== undefined) this.setGear(step.gear)
    await this.goTo(this.station(found.at.rect), 380, epoch, 'fly', null, found.at.rect)
    if (epoch !== this.epoch) return
    this.speak()
    this.pose('toss')
    this.aim(0.8 * this.face, -1)
    const hand = this.hand()
    const width = this.bounds().width
    tossChip(this.fx, step.label ?? '', hand.x, hand.y - CARRY_LIFT, this.x + SIZE / 2 > width / 2 ? -1 : 1)
    puff(this.fx, hand.x, hand.y, this.face, 0)
    this.move(TOSS, 360)
    squish(this.fx, found.el, 280)
    // Gone from the rack the moment it leaves Bit's hand.
    this.fire(step)
    await this.wait(this.duration(DWELL.toss), epoch)
  }

  /** A new best: arms up beside the render's tile and stars over it. */
  private async cheer(step: PresenceStep, found: Located, epoch: number) {
    await this.goTo(this.station(found.at.rect), 440, epoch, 'fly', null, found.at.rect)
    if (epoch !== this.epoch) return
    this.speak()
    this.pose('cheer')
    this.aim(0, 0)
    if (step.label) this.say(step.label)
    starBurst(this.fx, found.at.x, found.at.y)
    this.fire(step)
    ring(this.fx, found.at.rect, 700)
    this.move(HOP, 700)
    await this.wait(this.duration(DWELL.cheer), epoch)
  }

  /** Hammers a few times beside the target, then holds up a tiny glowing LoRA chip: the mined draft. */
  private async mint(step: PresenceStep, found: Located, epoch: number) {
    if (step.gear !== undefined) this.setGear(step.gear)
    await this.goTo(this.station(found.at.rect), 440, epoch, 'fly', null, found.at.rect)
    if (epoch !== this.epoch) return
    this.speak()
    this.pose('work')
    this.aim(0.8 * this.face, 1)
    this.move(TINKER, 420, 3)
    for (let i = 0; i < 3; i++) this.after(420 * (i + 0.62), () => { const hand = this.hand(); sparks(this.fx, hand.x, hand.y - 4, 4, 16) })
    await this.wait(this.duration(1300), epoch)
    if (epoch !== this.epoch) return
    this.pose('cheer')
    this.aim(0, 0)
    forgedChip(this.fx, step.label ?? 'forged!', this.x + SIZE * 0.5 - 22, this.y - 6)
    this.fire(step)
    this.say('Forged!')
    ring(this.fx, found.at.rect, 600)
    this.move(HOP, 650)
    await this.wait(this.duration(1300), epoch)
  }

  /** A camera flash from beside a tile: the finished picture appears with it. */
  private async snap(step: PresenceStep, found: Located, epoch: number) {
    if (step.gear !== undefined) this.setGear(step.gear)
    await this.goTo(this.station(found.at.rect), 420, epoch, 'fly', null, found.at.rect)
    if (epoch !== this.epoch) return
    this.speak()
    this.pose('press')
    this.eyesOn(found.at)
    this.move(PRESS, 420)
    flash(this.fx, found.at.rect, 480)
    this.after(100, () => this.fire(step))
    await this.wait(this.duration(DWELL.flash), epoch)
  }

  /** A shrug beside a tile that did not work out. */
  private async shrug(step: PresenceStep, found: Located, epoch: number) {
    if (step.gear !== undefined) this.setGear(step.gear)
    await this.goTo(this.station(found.at.rect), 400, epoch, 'fly', null, found.at.rect)
    if (epoch !== this.epoch) return
    this.speak()
    this.pose('confused')
    this.aim(0, 0.6)
    this.move(SHRUG, 750)
    this.fire(step)
    await this.wait(this.duration(DWELL.shrug), epoch)
  }

  /** A clapperboard snapped beside the target: Bit holds the board up and the stick comes down with "Action!"; the change lands on
   * the snap. */
  private async clap(step: PresenceStep, found: Located, epoch: number) {
    this.setGear(step.gear ?? 'clapperboard')
    await this.goTo(this.station(found.at.rect), 420, epoch, 'fly', null, found.at.rect)
    if (epoch !== this.epoch) return
    this.speak()
    this.pose('clap')
    this.eyesOn(found.at)
    this.move(CLAP, 700)
    this.part('.bit-clapstick', CLAPSTICK, 700)
    this.after(700 * SNAP, () => {
      const stick = this.onBit(STICK)
      clapBurst(this.fx, stick.x, stick.y)
      squish(this.fx, found.el, 280)
      ring(this.fx, found.at.rect, 500)
      this.say(step.label ?? 'Action!')
      this.fire(step)
    })
    await this.wait(this.duration(DWELL.clap), epoch)
  }

  /** A call through the megaphone: Bit stands beside the target, the megaphone pointed at it, and sound waves travel over; the
   * change lands as the first one arrives. */
  private async shout(step: PresenceStep, found: Located, epoch: number) {
    this.setGear(step.gear ?? 'megaphone')
    const { rect } = found.at
    await this.goTo(this.station(rect), 420, epoch, 'fly', null, rect)
    if (epoch !== this.epoch) return
    this.speak()
    this.pose('shout')
    this.eyesOn(found.at)
    this.move(SHOUT, 900)
    if (step.label) this.say(step.label)
    const bell = this.onBit(BELL), inset = Math.min(24, rect.width / 2)
    soundWaves(this.fx, bell, { x: clamp(bell.x, rect.x + inset, rect.x + rect.width - inset), y: found.at.y })
    this.after(WAVE_MS, () => { squish(this.fx, found.el, 300); ring(this.fx, rect, 500); this.fire(step) })
    await this.wait(this.duration(DWELL.shout), epoch)
  }

  /** The gavel comes down beside the target and a verdict badge (the score, a short word or both) lands on it; the change lands on
   * the blow, and Bit reacts to the verdict as to a judged score. */
  private async stamp(step: PresenceStep, found: Located, epoch: number) {
    this.setGear(step.gear ?? 'gavel')
    await this.goTo(this.station(found.at.rect), 420, epoch, 'fly', null, found.at.rect)
    if (epoch !== this.epoch) return
    this.speak()
    this.pose('stamp')
    this.eyesOn(found.at)
    this.part('.bit-arm', GAVEL, DWELL.stamp)
    this.move(STAMP, DWELL.stamp)
    const score = step.score ?? null
    const label = [score !== null ? scoreText(score) : null, step.label ?? null].filter(Boolean).join(' · ')
    const good = step.good ?? (score === null || score >= 6)
    this.after(DWELL.stamp * HIT, () => {
      if (label) stampBadge(this.fx, found.at.rect, label, good)
      squish(this.fx, found.el, 300)
      ring(this.fx, found.at.rect, 500)
      const strike = this.onBit(STRIKE)
      sparks(this.fx, strike.x, strike.y, 5, 18)
      this.fire(step)
    })
    await this.wait(this.duration(DWELL.stamp), epoch)
    if (epoch !== this.epoch) return
    await this.react(score, good, epoch)
  }

  /** Sits down beside the target (a video) with popcorn, eyes on it, has a handful and gets up again; the change lands once he is
   * seated. */
  private async watch(step: PresenceStep, found: Located, epoch: number) {
    this.setGear(step.gear ?? 'popcorn')
    await this.goTo(this.station(found.at.rect, 'seat'), 440, epoch, 'fly', null, found.at.rect)
    if (epoch !== this.epoch) return
    this.speak()
    this.pose('watch')
    this.eyesOn(found.at)
    const sit = this.sit()
    this.fire(step)
    await this.wait(this.duration(DWELL.watch * 0.45), epoch)
    if (epoch !== this.epoch) return
    this.munch()
    await this.wait(this.duration(DWELL.watch * 0.55), epoch)
    if (epoch !== this.epoch) return
    this.stand(sit)
  }

  /** The user reached for the locked view at (px, py): Bit stops what he does, comes over beside the pointer (never onto the
   * toolbar or the question's `card`) and holds up both hands, eyes on it. */
  async block(px: number, py: number, card: Rect | null = null) {
    this.pause()
    const epoch = this.epoch
    this.setGear(null)
    const pointer: Rect = { x: px - 12, y: py - 12, width: 24, height: 24 }
    const station = this.station(pointer, 'act', card ? [card] : [])
    if (this.hooks.options().reduced) {
      this.markDocked(false)
      this.resize(1, 0)
      this.setFace(station.face, false)
      this.x = station.at.x; this.y = station.at.y
      const bit = this.hooks.bit()
      if (bit) bit.style.transform = translate(station.at)
      this.hooks.setBubbles(this.bubblesAt(station.at, pointer))
    } else {
      await this.goTo(station, 320, epoch, 'fly', null, pointer)
      if (epoch !== this.epoch) return
    }
    this.pose('block')
    this.eyesOn({ x: px, y: py })
    this.blockLean = this.lean()
  }

  /** "Keep going": a nod and a word, then Bit picks his work up again. */
  async keepGoing(line: string) {
    const epoch = this.epoch
    this.unlean(this.blockLean); this.blockLean = null
    this.pose('inspect')
    this.aim(0, 0.6)
    this.move(NOD, 600)
    this.say(line)
    await this.wait(this.duration(600), epoch)
    this.resume()
  }

  /** "Stop and hand it over": Bit says so, puts his work away and blasts off home. */
  giveBack(line: string) {
    this.stop(false)
    this.pose('cheer')
    this.say(line)
    this.setGear(null)
    this.setHat(this.ownHat())
    this.ambientMode = null
    this.clearHome()
    this.homeTimer = window.setTimeout(() => { this.homeTimer = null; this.pose('idle'); void this.goHome() }, 900)
  }

  private own(element: HTMLElement, lifeMs: number) {
    const root = this.hooks.root()
    if (!root) return
    root.appendChild(element)
    this.effects.add(element)
    const timer = window.setTimeout(() => { this.timers.delete(timer); element.remove(); this.effects.delete(element) }, Math.max(100, lifeMs))
    this.timers.add(timer)
  }

  /** Runs `run` after `ms` of animation time, unless the player stops first. */
  private after(ms: number, run: () => void) {
    const epoch = this.epoch
    const timer = window.setTimeout(() => { this.timers.delete(timer); if (epoch === this.epoch) run() }, Math.max(0, this.duration(ms)))
    this.timers.add(timer)
  }

  private track(animation: Animation) {
    this.animations.add(animation)
    animation.finished.then(() => this.animations.delete(animation), () => this.animations.delete(animation))
    return animation
  }

  private wait(ms: number, epoch: number): Promise<void> {
    return new Promise((resolve) => {
      if (ms <= 0 || epoch !== this.epoch) { resolve(); return }
      const done = () => { clearTimeout(timer); this.waiters.delete(done); resolve() }
      const timer = window.setTimeout(done, ms)
      this.waiters.add(done)
    })
  }
}

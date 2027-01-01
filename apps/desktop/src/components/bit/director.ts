import type { Act, BitAdapter, Cue, Study } from './adapter'
import { ASK, record, text, type Choreography, type ToolEntry } from './choreography'
import type { HatId } from './hats'
import type { PresencePlayer } from './player'
import type { Beat, Stage } from './stage'

/** How long a call may run without any beat before Bit says what it is up to. */
const ANNOUNCE_MS = 900
/** Beats that arrive together are performed together. */
const SETTLE_MS = 120
/** After the model has answered a question, Bit keeps studying its target this long for the verdict to arrive. */
const VERDICT_WAIT_MS = 3000
/** How many targets put up for judging are remembered. */
const RECENT = 12

export type DirectorOptions = {
  /** false = the avatar is off: nothing is performed and every change shows at once */
  enabled: () => boolean
}

/**
 * Turns the stage's beats into what Bit performs, in order, and follows the agent's tool calls of the live turn for what Bit says
 * and carries (and for looking at something when a call changes nothing on screen). Each beat's step starts and commits through
 * the stage, so a change shows at the moment Bit performs it. Between choreographies Bit rests in his dock, thinking (the model
 * works, no call runs), at work (a long call runs) or standing by, or studies what a question to the model is about, beside it,
 * until its verdict lands. Every plugin-specific decision is the adapter's.
 */
export class Director<S, B extends Beat<S>> {
  private seen: Map<string, { ended: boolean }> | null = null
  private entries: ToolEntry[] = []
  private turn = false
  private tool: { name: string; input: Record<string, unknown>; said: boolean } | null = null
  /** a target Bit already studied for the running call (its verdict then plays alone) */
  private inspected: string | null = null
  /** what Bit studies while the model judges it; `until` is set once the model has answered */
  private studying: (Study & { ask: string; until: number | null }) | null = null
  /** a study that waits for what it judges to show (the picture appears first, then Bit judges it) */
  private studyAfter: { target: string; choreography: Choreography } | null = null
  /** the targets put up for judging lately, oldest first: the ones a question is likely about */
  private recent: string[] = []
  /** the targets a question was already about (a second rating of a batch is about the next one) */
  private studied = new Set<string>()
  private timers = new Set<number>()
  private pumping: number | null = null
  private offs: (() => void)[] = []
  private disposed = false

  constructor(private adapter: BitAdapter<S, B>, private stage: Stage<S, B>, private player: PresencePlayer, private options: DirectorOptions) {
    this.offs.push(stage.on('beats', () => this.schedule()), stage.on('flush', () => this.later(() => { this.player.stop(); this.player.setAmbient(null); this.reassert() }, 0)))
    this.schedule()
  }

  dispose() {
    this.disposed = true
    for (const off of this.offs) off()
    this.offs = []
    for (const timer of this.timers) clearTimeout(timer)
    this.timers.clear()
    this.pumping = null
  }

  /** The agent's tool calls of the live turn (null until loaded; the calls there at the first load are history). */
  setTools(entries: ToolEntry[] | null) {
    if (!entries || this.disposed) return
    this.entries = entries
    if (!this.seen) { this.seen = new Map(entries.map((entry) => [entry.id, { ended: true }])); this.reassert(); return }
    for (const entry of entries) {
      const known = this.seen.get(entry.id)
      if (!known) {
        this.seen.set(entry.id, { ended: !entry.running })
        if (this.options.enabled()) {
          if (entry.name !== ASK) this.started(entry)
          else if (entry.running) this.asked(entry)
        }
        continue
      }
      if (!known.ended && !entry.running) {
        known.ended = true
        if (entry.name === ASK && this.studying?.ask === entry.id) {
          // answered: the verdict lands with the next update of the state; Bit keeps looking until it does (or a moment passes)
          this.studying.until = Date.now() + VERDICT_WAIT_MS
          this.later(() => this.reassert(), VERDICT_WAIT_MS + 50)
        }
      }
    }
    this.reassert()
  }

  /** Whether the agent's turn runs. */
  setTurn(running: boolean) {
    if (this.turn === running) return
    this.turn = running
    if (!running) { this.tool = null; this.inspected = null; this.studying = null; this.studyAfter = null }
    this.reassert()
  }

  private act(name: string): Act<S, B> | undefined { return Object.hasOwn(this.adapter.acts, name) ? this.adapter.acts[name] : undefined }

  /** What the adapter's hooks are told; `inspected` reads (and uses up) the director's mark as it is then. */
  private cue(): Cue<S, B> {
    return {
      stage: this.stage,
      tool: this.tool,
      recent: this.recent,
      studied: this.studied,
      inspected: (target) => { if (this.inspected !== target) return false; this.inspected = null; return true },
      lands: (beat) => ({ onStart: () => this.stage.start(beat), onCommit: (progress) => this.stage.commit(beat, progress) }),
    }
  }

  /** Studying while the model judges; thinking while it works with no call running; at work during a long call (in the call's
   * hat); standing by otherwise. All but studying happen in Bit's dock. */
  private reassert() {
    if (this.disposed) return
    const running = this.entries.filter((entry) => entry.running && entry.name !== ASK)
    const asking = this.entries.some((entry) => entry.running && entry.name === ASK)
    const study = this.studying && (asking || (this.studying.until !== null && Date.now() < this.studying.until)) ? this.studying : null
    if (!this.turn || !this.options.enabled()) { this.player.setAmbient(null); return }
    if (study) { this.player.setAmbient(study.how ?? 'study', { target: study.target, fallback: study.fallback, hat: study.hat }); return }
    const hat = running.length ? this.act(running[running.length - 1].name)?.hat : undefined
    this.player.setAmbient(!running.length ? 'think' : running.some((entry) => this.adapter.long?.has(entry.name)) ? 'work' : 'stay', { hat })
  }

  /** A tool puts a question to the model (a rating while a search runs, an attribution): Bit goes over and studies what it is
   * about until the verdict lands, which then plays as the verdict alone. */
  private asked(entry: ToolEntry) {
    const cue = this.cue()
    const found = this.adapter.study?.about(entry, cue)
    if (!found) return
    const study: Study = { ...found, hat: found.hat !== undefined ? found.hat : this.tool ? this.act(this.tool.name)?.hat : undefined }
    this.studied.add(study.target)
    this.studying = { ...study, ask: entry.id, until: null }
    if (this.inspected !== study.target) {
      const opening = this.opening(entry, study)
      // the question can reach the view before what it is about does: Bit studies it right after it shows
      if (this.adapter.study?.shown?.(study, cue) ?? true) { this.inspected = study.target; this.player.enqueue(opening) } else this.studyAfter = { target: study.target, choreography: opening }
    }
    this.reassert()
  }

  /** Bit's way over to what a question is about: glasses on and a first look at it, or a seat beside it with popcorn. */
  private opening(entry: ToolEntry, study: Study): Choreography {
    const label = text(record(entry.input).label) ?? ''
    if (study.how === 'watch') {
      return { id: `${entry.id}:watch`, gear: 'popcorn', hat: study.hat, state: 'watch', line: study.line !== undefined ? study.line : 'Let me watch…', steps: [{ action: 'watch', target: study.target, fallback: study.fallback }] }
    }
    return {
      id: `${entry.id}:study`, gear: 'glasses', hat: study.hat, state: 'inspect', line: study.line !== undefined ? study.line : /^rating/i.test(label) ? 'Judging it…' : 'Let me look…',
      steps: [{ action: 'judge', target: study.target, fallback: study.fallback, stage: 'inspect', score: null }],
    }
  }

  private later(run: () => void, ms: number) {
    const timer = window.setTimeout(() => { this.timers.delete(timer); if (!this.disposed) run() }, ms)
    this.timers.add(timer)
  }

  private started(entry: ToolEntry) {
    const input = record(entry.input)
    this.tool = { name: entry.name, input, said: false }
    const act = this.act(entry.name)
    if (!act) return
    const cue = this.cue()
    const line = act.line(input), step = act.step?.(input, cue) ?? null
    const hat: HatId | null | undefined = act.hat
    if (step) {
      // a call that changes nothing on screen by itself: Bit acts it out at once
      this.tool.said = true
      if (act.studies) this.inspected = act.studies(input, cue)
      this.player.enqueue({ id: `${entry.id}:start`, gear: act.gear, hat, state: act.state ?? 'idle', line, steps: [step] })
      return
    }
    if (line === null) return
    // The call's changes show as beats; if none come, Bit says what it is up to.
    const tool = this.tool
    this.later(() => {
      if (tool.said || this.tool !== tool) return
      tool.said = true
      this.player.enqueue({ id: `${entry.id}:start`, gear: act.gear, hat, state: 'work', line, steps: [] })
    }, ANNOUNCE_MS)
  }

  private schedule() {
    if (this.disposed || this.pumping !== null) return
    this.pumping = window.setTimeout(() => { this.pumping = null; this.timers.delete(timer); if (!this.disposed) this.perform() }, SETTLE_MS)
    const timer = this.pumping
    this.timers.add(timer)
  }

  private perform() {
    if (!this.options.enabled()) { this.stage.flush(); return }
    const beats = this.stage.unclaimed().filter((beat) => beat.kind !== 'sync')
    if (!beats.length) return
    this.stage.claim(beats)
    const study = this.adapter.study
    if (study?.subjects) for (const beat of beats) this.recent = [...this.recent, ...study.subjects(beat)].slice(-RECENT)
    const studying = this.studying
    const verdict = studying !== null && study !== undefined && beats.some((beat) => study.verdict(beat, studying.target))
    const cue = this.cue()
    for (let i = 0; i < beats.length; i++) {
      const group = [beats[i]]
      for (let next = beats[i + 1]; next && this.adapter.together?.(group[0], next); next = beats[i + 1]) { group.push(next); i++ }
      const waiting = this.studyAfter
      // the verdict came without what it judges ever showing (it failed to load, or arrived all at once): the whole judging plays here
      if (waiting && study && group.some((beat) => study.verdict(beat, waiting.target))) this.studyAfter = null
      const choreography = this.adapter.perform(group, cue)
      if (choreography) this.player.enqueue(choreography)
      else for (const beat of group) this.stage.commit(beat)
      if (this.studyAfter && study?.reveals && group.some((beat) => study.reveals!(beat, this.studyAfter!.target))) {
        const { target, choreography: opening } = this.studyAfter
        this.studyAfter = null
        if (this.studying?.target === target) { this.inspected = target; this.player.enqueue(opening) }
      }
    }
    // the studied target's verdict is on its way to the screen (as the choreography just queued): the study is over
    if (verdict) { this.studying = null; this.reassert() }
  }
}

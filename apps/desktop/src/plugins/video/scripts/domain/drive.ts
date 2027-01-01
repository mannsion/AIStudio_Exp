import type { DrawingView, DriveScope, Entity, EntityKind, FilmRecipe, ScriptsItem, ScriptsSession, Shot } from '../contracts/types'
import type { DerivedShot } from './derive'
import { CHECK_TRIES } from './check'
import { continuesOf, deriveScript, dressedOf, frameStale, lookNeeded, type DeriveOptions } from './derive'

/**
 * What a drive does next, in the order a film is made: the story and its shots, the World's cards, then shot by shot in story order
 * the drawings that shot needs (the front first, then the view the camera sees), its scene drawing when it starts in a pose the
 * references cannot give, its take, and the film; a drive over the whole script that keeps going then asks for the next scene. Each
 * step says who makes it (`act`): the code (server/driver.ts: drawings, frames, takes, waits and the film, with no model turn) or Bit
 * (the story, and a fix the code cannot make: a piece of work that failed twice, a broken rule, a bad verdict while checks are on).
 * Pure: the driver, the status line, the profile's State and the drive tools read it. Nothing waits for the user: the first take of a
 * shot is its take until someone chooses another.
 */

/** What makes a step: Bit (a model turn), or the code, one call each. */
export type DriveAct =
  /** `more`: the request for more shots when the script is shorter than asked (the driver counts it on the drive) */
  | { kind: 'bit'; more?: true }
  | { kind: 'draw'; entity: string; appearance: string; view: DrawingView; side: string | null }
  /** a dressed look of a shot (`set`: its derivation's `looks`): a character's drawing dressed in its garment drawings */
  | { kind: 'look'; shot: string; set: string }
  | { kind: 'frame'; shot: string; role: 'first' | 'last'; instruction: string | null }
  | { kind: 'render'; shot: string }
  /** a cut whose picture failed its count twice: the shot continues the take before instead, said in words for the journal */
  | { kind: 'continue'; shot: string; reason: string }
  /** after an extra render, the better of the shot's takes is its take, said in words for the journal */
  | { kind: 'choose'; shot: string; take: string; reason: string }
  | { kind: 'stitch' }
  /** work already queued or running: the driver waits for it on its completion */
  | { kind: 'wait'; items: string[] }
  /** something the user stopped while the drive made it: the drive halts with the reason instead of making it again */
  | { kind: 'halt'; reason: string }

/** The next piece of work: its scope, what is unfinished, the tools that do it, a literal example call, its shot and who makes it. */
export type DriveStep = { scope: DriveScope; step: string; tools: string[]; hint: string; shot: string | null; act: DriveAct }

/** `failedSince`: work that failed before this time is not counted against a retry (default: when the drive started). */
export type DriveOptions = DeriveOptions & { failedSince?: number }

/** The scopes in the order a drive goes through them; `drive.until` names the last one it makes. */
const SCOPES: readonly DriveScope[] = ['story', 'world', 'drawings', 'takes']
const SCOPE_WORDS: Record<DriveScope, string> = { story: 'the story', world: 'the World', drawings: 'the drawings and scene drawings', takes: 'the takes and the film' }

/** How many times one piece of work is made before a failure goes to Bit: once, then once again. */
export const JOB_TRIES = 2
/** How many shots past one whose take renders the drive looks ahead for work it can start meanwhile (drawings, frames, takes in line). */
const LOOKAHEAD = 2

/** How many times a drive asks Bit for more shots when the script is shorter than the user asked; then it goes on, flagged. */
export const MORE_SHOTS_TRIES = 2
/** The share of the running time asked that the shots' seconds must reach. */
const ENOUGH_TIME = 0.9

/** Whether a drive is over the whole script (no scene or shot filter); no drive reads as the whole script. */
const wholeScript = (drive: ScriptsSession['drive']) => !drive || (!drive.scenes && !drive.shots && !drive.shotNumbers?.length)

const secondsWords = (seconds: number) => `${Math.round(seconds)} s`

/**
 * What the script is short of against the size the user asked for (`memory.asked`), in words with both numbers: fewer shots than
 * asked, or shots whose seconds add up to under 90% of the running time asked. Empty when nothing was asked or nothing is short.
 */
export function shortOfAsked(session: Pick<ScriptsSession, 'shots' | 'memory'>): string[] {
  const asked = session.memory?.asked
  if (!asked) return []
  const short: string[] = []
  if (asked.shots && session.shots.length < asked.shots) short.push(`the script has ${session.shots.length} ${session.shots.length === 1 ? 'shot' : 'shots'}; you asked for ${asked.shots}`)
  const seconds = session.shots.reduce((sum, shot) => sum + (Number.isFinite(shot.seconds) ? shot.seconds : 0), 0)
  if (asked.seconds && seconds < asked.seconds * ENOUGH_TIME) short.push(`the script runs ${secondsWords(seconds)}; you asked for ${secondsWords(asked.seconds)}`)
  return short
}

/** Double quotes in a call's text become single ones, so the call stays one quoted argument. */
const quote = (text: string) => text.replace(/"/g, "'")

const bitStep = (scope: DriveScope, step: string, tools: string[], hint: string, shot: string | null = null): DriveStep =>
  ({ scope, step, tools, hint, shot, act: { kind: 'bit' } })
const codeStep = (scope: DriveScope, step: string, hint: string, act: DriveAct, shot: string | null = null): DriveStep =>
  ({ scope, step, tools: [], hint, shot, act })

/** Whether the code makes a step (no model turn). */
export const byCode = (step: DriveStep) => step.act.kind !== 'bit'

/** Whether a script checks its work: off unless set. */
export const checksOf = (session: Pick<ScriptsSession, 'settings'>) => session.settings.checks === true

/** Whether an item still needs a look: no verdict, or only the rules' own, and no rules failure to fix first. */
const needsLook = (item: ScriptsItem) => !item.finish && item.check?.rules?.ok !== false && (!item.check || item.check.by === 'rules')
/**
 * A ready take is done: with checks off as soon as it is made; with checks on only when its check is ok and the rules did not fail it
 * (a finishing run stands on its source's check).
 */
const passed = (item: ScriptsItem | undefined, checks: boolean) =>
  !!item && item.state === 'ready' && (!checks || item.finish ? true : item.check?.ok === true && item.check.rules?.ok !== false)

/** A picture or take end whose people count is over what it can show (the one-picture rules check). */
export const countedOver = (item: ScriptsItem) => item.check?.by === 'rules' && item.check.signals?.frames === 1 && item.check.ok === false

/** A picture or take end whose people count is under what it should show (only noted on the record). */
export const countedUnder = (item: ScriptsItem) => {
  const signals = item.check?.by === 'rules' && item.check.signals?.frames === 1 ? item.check.signals : null
  return !!signals && (signals.people.at(-1) ?? 0) < signals.expected.min
}

/** A wide or full shot whose camera holds still: everyone the shot ends with should be in its last frame. */
const stillWide = (shot: Shot) => (shot.camera.framing === 'wide' || shot.camera.framing === 'full') && shot.camera.move === 'static'

/** How far a take's end count is from what it should show (0: within it). */
const countMiss = (item: ScriptsItem) => {
  const signals = item.check?.by === 'rules' && item.check.signals?.frames === 1 ? item.check.signals : null
  if (!signals) return 0
  const found = signals.people.at(-1) ?? 0
  return found > signals.expected.max ? found - signals.expected.max : found < signals.expected.min ? signals.expected.min - found : 0
}

/** The better of a shot's takes: one whose check passed beats one that did not, then the count nearer what it should show, then the newest. */
export function bestTake(takes: readonly ScriptsItem[]): ScriptsItem {
  return [...takes].sort((a, b) => Number(a.check?.ok === false) - Number(b.check?.ok === false) || countMiss(a) - countMiss(b) || b.createdAt - a.createdAt)[0]!
}

/** A take end's count in words: "its last frame shows 1 person where 2 are expected". */
const endWords = (item: ScriptsItem) => {
  const signals = item.check!.signals!
  const found = signals.people.at(-1) ?? 0
  const people = `${found} ${found === 1 ? 'person' : 'people'}`
  if (found > signals.expected.max) return `its last frame shows ${people} where ${signals.expected.max} ${signals.expected.max === 1 ? 'fits' : 'fit'}`
  return `its last frame shows ${people} where ${signals.expected.min} ${signals.expected.min === 1 ? 'is' : 'are'} expected`
}

const busy = (item: ScriptsItem | undefined, running: (itemId: string) => boolean) =>
  !!item && (item.state === 'queued' || item.state === 'running' || running(item.id))

/** The step that waits for work already queued or running. */
const waitFor = (scope: DriveScope, what: string, items: readonly ScriptsItem[], shot: string | null): DriveStep =>
  codeStep(scope, `wait for ${what} to finish`, '', { kind: 'wait', items: items.map((item) => item.id) }, shot)

/** The view every other view of an entity is edited from: a place's wide plate, everything else's front. */
const baseView = (kind: EntityKind): DrawingView => kind === 'place' ? 'wide' : 'front'

/** What one drive pass knows: the items, what runs, whether checks are on and since when failures count. */
type Pass = { session: ScriptsSession; items: readonly ScriptsItem[]; byId: Map<string, ScriptsItem>; running: (itemId: string) => boolean; checks: boolean; since: number; started: number }

/** Work of one kind that failed since the drive (or Bit's last fix) began: what decides when Bit is asked. */
const failedSince = (pass: Pass, match: (item: ScriptsItem) => boolean) =>
  pass.items.filter((item) => item.state === 'failed' && item.createdAt >= pass.since && match(item)).sort((a, b) => b.createdAt - a.createdAt)

/** The step for work that failed JOB_TRIES times: Bit reads why and fixes what the code cannot. */
const fixStep = (scope: DriveScope, what: string, failed: readonly ScriptsItem[], tools: string[], hint: string, shot: string | null): DriveStep =>
  bitStep(scope, `fix ${what}: it failed ${failed.length} times (${quote(failed[0]?.error?.trim() || 'the engine gave no reason')})`, tools, hint, shot)

/** What a drive knows around one shot: the shot before it in its scene, whether that one is in the drive's scope, its number, and the shots before it in the drive. */
type Around = { previous: Shot | null; previousInScope: boolean; previousNumber: number; earlier: readonly DerivedShot[] }

/**
 * The drawing one shot needs next: the first missing need, its look's front (or wide plate) first, since every other view is an edit
 * of it. A slot whose drawing failed JOB_TRIES times goes to Bit. Null when every need is drawn or being drawn.
 */
function drawingStep(pass: Pass, derived: DerivedShot): DriveStep | { wait: ScriptsItem[] } | null {
  const { session, byId, running } = pass
  const label = `shot ${derived.number}`
  const waiting: ScriptsItem[] = []
  for (const need of derived.needs) {
    const own = need.drawing?.item ? byId.get(need.drawing.item) : undefined
    if (busy(own, running)) { waiting.push(own!); continue }
    if (need.state !== 'missing') continue
    const entity = session.entities.find((one) => one.id === need.entity)
    const appearance = entity?.appearances.find((one) => one.id === need.appearance)
    if (!entity || !appearance) continue
    const base = baseView(entity.kind)
    let slot = { view: need.view, side: need.side }
    let look = appearance
    // a character's other appearances are edits of its first appearance's front: that front comes first
    const primary = entity.kind === 'character' ? entity.appearances[0] : undefined
    if (primary && primary !== appearance) {
      const first = primary.drawings.find((drawing) => drawing.view === base && drawing.side === null && drawing.item)
      const firstItem = first?.item ? byId.get(first.item) : undefined
      if (busy(firstItem, running)) { waiting.push(firstItem!); continue }
      if (firstItem?.state !== 'ready') { look = primary; slot = { view: base, side: null } }
    }
    if (look === appearance && !(need.view === base && need.side === null)) {
      const front = appearance.drawings.find((drawing) => drawing.view === base && drawing.side === null && drawing.item)
      const frontItem = front?.item ? byId.get(front.item) : undefined
      if (busy(frontItem, running)) { waiting.push(frontItem!); continue }
      if (frontItem?.state !== 'ready') slot = { view: base, side: null }
    }
    const lookWords = !/^as written$/i.test(look.label) ? `, appearance="${quote(look.label)}"` : ''
    const call = `draw(entity="${quote(entity.name)}"${lookWords}, view="${slot.view}"${slot.side ? `, side="${quote(slot.side)}"` : ''})`
    const failed = failedSince(pass, (item) => item.kind === 'drawing' && !dressedOf(item) && item.for.entity === entity.id && item.for.appearance === look.id && item.for.view === slot.view)
    if (failed.length >= JOB_TRIES) {
      return fixStep('drawings', `${entity.name}'s ${slot.view} drawing`, failed, ['set_entity', 'draw', 'edit_drawing'], `set_entity(entity="${quote(entity.name)}", card="...") then ${call}`, derived.shot.id)
    }
    return codeStep('drawings', `draw ${entity.name} ${label} needs (${slot.view})`, call, { kind: 'draw', entity: entity.id, appearance: look.id, view: slot.view, side: slot.side }, derived.shot.id)
  }
  return waiting.length ? { wait: waiting } : null
}

/** One shot's next piece of work, or null when it is done (its drawings, its scene drawing when it wants one, and a take made for it as it is now). */
function shotStep(pass: Pass, derived: DerivedShot, around: Around): DriveStep | null {
  const { session, items, byId, running, checks } = pass
  const { shot, number } = derived
  const continued = continuesOf(session, shot, around.previous)
  const label = `shot ${number}`

  // the drawings it needs, only those, when it needs them
  const drawing = drawingStep(pass, derived)
  if (drawing && 'act' in drawing) return drawing
  if (drawing) return waitFor('drawings', `the drawings ${label} needs`, drawing.wait, shot.id)

  // the dressed looks it shows, in the order they are dressed from one another: each as soon as the one picture it is edited from is
  // ready (different characters' at once)
  const looking: ScriptsItem[] = []
  for (const look of derived.looks.filter((one) => lookNeeded(one, derived.wantsLast))) {
    const made = items.filter((item) => item.kind === 'drawing' && dressedOf(item)?.key === look.key)
    if (look.state === 'making') { looking.push(...made.filter((item) => busy(item, running))); continue }
    if (look.state === 'ready' || !look.source) continue
    const who = session.entities.find((one) => one.id === look.entity)?.name ?? 'someone'
    const failed = failedSince(pass, (item) => item.kind === 'drawing' && dressedOf(item)?.set === look.set)
    if (failed.length >= JOB_TRIES) return fixStep('drawings', `${who}'s dressed look`, failed, ['read_shot', 'set_entity'], `read_shot(shot=${number})`, shot.id)
    return codeStep('drawings', `dress ${who} as ${label} shows them`, `read_shot(shot=${number})`, { kind: 'look', shot: shot.id, set: look.set }, shot.id)
  }
  if (looking.length) return waitFor('drawings', `the dressed looks ${label} shows`, looking, shot.id)

  // its scene drawing: the first frame, when someone starts in a pose the references alone cannot give
  const framesOf = (role: 'first' | 'last') => items.filter((item) => item.kind === 'frame' && item.for.shot === shot.id && item.for.role === role)
  const frames = framesOf('first')
  const busyFrames = frames.filter((item) => busy(item, running))
  const composeFirst = (step: string, instruction: string | null): DriveStep => {
    const failed = failedSince(pass, (item) => item.kind === 'frame' && item.for.shot === shot.id && item.for.role === 'first')
    if (failed.length >= JOB_TRIES) return fixStep('drawings', `the scene drawing of ${label}`, failed, ['set_events', 'set_start', 'compose_frame'], `read_shot(shot=${number})`, shot.id)
    return codeStep('drawings', step, `compose_frame(shot=${number}, role="first"${instruction ? `, instruction="${quote(instruction)}"` : ''})`, { kind: 'frame', shot: shot.id, role: 'first', instruction }, shot.id)
  }
  if (!continued && derived.wantsFrame && !derived.first?.item) {
    if (busyFrames.length) return waitFor('drawings', `the scene drawing of ${label}`, busyFrames, shot.id)
    // a cut inside a scene is drawn from the end of the take before it: that take comes first, and one being made again is waited
    // for (a frame drawn from the take it replaces would be out of date when it finished)
    const replacing = derived.cuts && around.previous ? items.filter((item) => item.kind === 'take' && item.for.shot === around.previous!.id && busy(item, running)) : []
    if (replacing.length) return waitFor('takes', `the take of shot ${around.previousNumber}, which ${label} cuts from`, replacing, shot.id)
    if (derived.cuts && !derived.cutFrom && around.previous) {
      if (around.previousInScope) return null
      return bitStep('takes', `${label} cuts from shot ${around.previousNumber}, which has no take: render shot ${around.previousNumber} first`, ['render'], `render(shots=[${around.previousNumber}])`, shot.id)
    }
    return composeFirst(`draw the scene of ${label}: its first frame, everyone in their starting pose`, null)
  }

  // a scene drawing composed for an older shot (its words, its people or their pictures changed since) is composed again first
  const first = derived.first?.item ? byId.get(derived.first.item) : undefined
  if (first?.kind === 'frame' && frameStale(session, items, first, derived)) {
    if (busyFrames.length) return waitFor('drawings', `the scene drawing of ${label}`, busyFrames, shot.id)
    const replacing = derived.cuts && around.previous ? items.filter((item) => item.kind === 'take' && item.for.shot === around.previous!.id && busy(item, running)) : []
    if (replacing.length) return waitFor('takes', `the take of shot ${around.previousNumber}, which ${label} cuts from`, replacing, shot.id)
    return composeFirst(`draw the scene of ${label} again: its scene drawing is out of date`, typeof first.recipe?.own === 'string' ? first.recipe.own : null)
  }

  // a scene drawing whose people count stayed over after its own redo is never rendered from: a cut continues the take before
  // instead (a move reaches its framing); a scene's opening is composed once more, then used as it is, flagged
  if (!continued && first?.kind === 'frame' && first.state === 'ready' && countedOver(first)) {
    const found = first.check!.signals!.people.at(-1) ?? 0
    const fit = first.check!.signals!.expected.max
    if (derived.cutFrom) {
      const reason = `Shot ${number}'s cut picture showed ${found} ${found === 1 ? 'person' : 'people'} where at most ${fit} ${fit === 1 ? 'fits' : 'fit'}, twice: it now continues the take before`
      return codeStep('takes', `make ${label} continue the take before: ${reason}`, `set_shot(shot=${number}, continues=true)`, { kind: 'continue', shot: shot.id, reason }, shot.id)
    }
    if (frames.filter((item) => item.createdAt >= pass.started).length < 2) {
      if (busyFrames.length) return waitFor('drawings', `the scene drawing of ${label}`, busyFrames, shot.id)
      return composeFirst(`draw the scene of ${label} again: it showed ${found} people where at most ${fit} fit`, null)
    }
  }

  // with checks on, a composed scene drawing is looked at and judged; a bad one is composed again, up to CHECK_TRIES times
  if (checks && first?.kind === 'frame' && first.state === 'ready') {
    if (needsLook(first)) {
      return bitStep('drawings', `look at the scene drawing of ${label} and judge it`, ['look', 'judge'], `look(shot=${number}, what="frame") then judge(shot=${number}, what="frame", ok=true|false, problems=["..."])`, shot.id)
    }
    if (first.check?.ok === false) {
      if (busyFrames.length) return waitFor('drawings', `the scene drawing of ${label}`, busyFrames, shot.id)
      if (frames.length >= CHECK_TRIES + 1) {
        return bitStep('drawings', `${label}'s scene drawing failed its check ${frames.length} times: fix the words of the shot or its references, then compose_frame`, ['set_events', 'compose_frame'], `compose_frame(shot=${number}, role="first")`, shot.id)
      }
      const problem = first.check.problems[0] ?? null
      return composeFirst(`draw the scene of ${label} again: it failed its check${problem ? ` (${quote(problem)})` : ''}`, problem)
    }
  }

  // a shot that continues the one before starts from that shot's finished take, and takes are made one at a time in story order
  const takeOf = (id: string) => items.filter((item) => item.kind === 'take' && item.for.shot === id)
  const beforeBlock = (): { step: DriveStep | null } | null => {
    if (!continued || !around.previous) return null
    const before = around.previous
    const beforeLabel = `shot ${around.previousNumber}`
    const busyBefore = takeOf(before.id).filter((item) => busy(item, running))
    if (busyBefore.length) return { step: waitFor('takes', `the take of ${beforeLabel}`, busyBefore, shot.id) }
    for (const earlier of around.earlier) {
      const busyEarlier = takeOf(earlier.shot.id).filter((item) => busy(item, running))
      if (busyEarlier.length) return { step: waitFor('takes', `the take of shot ${earlier.number}`, busyEarlier, shot.id) }
    }
    const chosen = before.chosenTake ? items.find((item) => item.id === before.chosenTake) : undefined
    if (chosen?.state === 'ready' && !passed(chosen, checks)) {
      if (around.previousInScope) return { step: null }
      return { step: bitStep('takes', `${beforeLabel}'s take is not checked or failed its check: ${label} continues it`, ['look', 'judge', 'render'], `look(shot=${around.previousNumber}, what="take")`, shot.id) }
    }
    if (!chosen || chosen.state !== 'ready') {
      if (around.previousInScope) return { step: null }
      return { step: bitStep('takes', `${label} continues ${beforeLabel}, which has no take: render ${beforeLabel} first, or set ${label} fresh`, ['render', 'set_shot'], `render(shots=[${around.previousNumber}])`, shot.id) }
    }
    return null
  }

  // its last frame (scripts made shot by shot only): where the shot ends when that differs from where it starts, drawn once the first frame stands
  if (first?.kind === 'frame' && first.state !== 'ready' && busy(first, running)) return waitFor('drawings', `the scene drawing of ${label}`, [first], shot.id)
  if (derived.wantsLast) {
    const lasts = framesOf('last')
    const last = derived.last?.item ? byId.get(derived.last.item) : undefined
    const busyLasts = lasts.filter((item) => busy(item, running))
    if (busyLasts.length) return waitFor('drawings', `the last frame of ${label}`, busyLasts, shot.id)
    let again: { step: string; own: string | null } | null = null
    if (!last || last.kind !== 'frame' || last.state !== 'ready') {
      again = { step: `draw the picture ${label} ends on: its last frame`, own: null }
    } else if (frameStale(session, items, last, derived)) {
      again = { step: `draw the last frame of ${label} again: it is out of date`, own: typeof last.recipe?.own === 'string' ? last.recipe.own : null }
    } else if (checks && needsLook(last)) {
      const name = quote(last.label)
      return bitStep('drawings', `look at the last frame of ${label} and judge it`, ['look', 'judge'], `look(shot=${number}, item="${name}") then judge(item="${name}", ok=true|false, problems=["..."])`, shot.id)
    } else if (checks && last.check?.ok === false) {
      if (lasts.length >= CHECK_TRIES + 1) {
        return bitStep('drawings', `${label}'s last frame failed its check ${lasts.length} times: fix the words of the shot or its references, then compose_frame`, ['set_events', 'compose_frame'], `compose_frame(shot=${number}, role="last")`, shot.id)
      }
      const problem = last.check.problems[0] ?? null
      again = { step: `draw the last frame of ${label} again: it failed its check${problem ? ` (${quote(problem)})` : ''}`, own: problem }
    }
    if (again) {
      const blocked = beforeBlock()
      if (blocked) return blocked.step
      const failed = failedSince(pass, (item) => item.kind === 'frame' && item.for.shot === shot.id && item.for.role === 'last')
      if (failed.length >= JOB_TRIES) return fixStep('drawings', `the last frame of ${label}`, failed, ['set_events', 'compose_frame'], `read_shot(shot=${number})`, shot.id)
      return codeStep('drawings', again.step, `compose_frame(shot=${number}, role="last"${again.own ? `, instruction="${quote(again.own)}"` : ''})`, { kind: 'frame', shot: shot.id, role: 'last', instruction: again.own }, shot.id)
    }
  }

  // one take, made for the shot as it is now; a take made for older words is made again
  const takes = takeOf(shot.id)
  const current = takes.filter((item) => item.key === derived.key)
  const busyTakes = current.filter((item) => busy(item, running))
  if (busyTakes.length) return waitFor('takes', `the take of ${label}`, busyTakes, shot.id)
  const ready = current.filter((item) => item.state === 'ready')
  if (ready.length) {
    if (!checks) {
      // its last frame shows more people than the shot ends with (a duplicate): rendered once more, never twice in a drive
      const chosen = (shot.chosenTake ? ready.find((item) => item.id === shot.chosenTake) : undefined) ?? ready[0]!
      // after the extra renders the better take is the shot's take: one whose count passed, then the nearer count, then the newest.
      // Two takes both over the maximum (a duplicate twice) get a third and last try: the second try often fixes it
      const rendered = ready.filter((item) => item.createdAt >= pass.started && !item.finish)
      if (rendered.length === 2 && countedOver(bestTake(rendered))) {
        const best = bestTake(rendered)
        return codeStep('takes', `render ${label} again, third and last try: ${endWords(best)}`, `render(shots=[${number}])`, { kind: 'render', shot: shot.id }, shot.id)
      }
      if (rendered.length >= 2) {
        const best = bestTake(rendered)
        if (best.id !== chosen.id) {
          const newer = rendered.reduce((a, b) => (b.createdAt >= a.createdAt ? b : a))
          const reason = `Shot ${number}'s newer take: ${newer.check?.signals ? endWords(newer) : 'it did worse'}; the earlier take stays`
          return codeStep('takes', `keep the better take of ${label}: ${reason}`, `read_shot(shot=${number})`, { kind: 'choose', shot: shot.id, take: best.id, reason }, shot.id)
        }
        return null
      }
      const over = countedOver(chosen)
      // a wide or full shot with a camera that holds still whose end lost someone (they walked out of frame) is rendered once more
      // too: the next shot opens on it. A moving camera's end framing is its own: only noted
      const short = stillWide(shot) && countedUnder(chosen)
      const made = takes.filter((item) => item.createdAt >= pass.started && !item.finish).length
      if ((over || short) && made < 2) return codeStep('takes', `render ${label} again, second try: ${endWords(chosen)}`, `render(shots=[${number}])`, { kind: 'render', shot: shot.id }, shot.id)
      return null
    }
    const chosen = (shot.chosenTake ? ready.find((item) => item.id === shot.chosenTake) : undefined) ?? ready[0]!
    if (needsLook(chosen)) {
      return bitStep('takes', `look at the take of ${label} and judge it`, ['look', 'judge'], `look(shot=${number}, what="take") then judge(shot=${number}, what="take", ok=true|false, problems=["..."])`, shot.id)
    }
    if (chosen.check?.ok !== false && chosen.check?.rules?.ok !== false) return null
    const why = (chosen.check?.rules?.ok === false ? chosen.check.rules.problems : chosen.check?.problems ?? []).map(quote).join('; ')
    if (ready.length < CHECK_TRIES + 1) {
      return codeStep('takes', `render ${label} again: ${why || 'its take failed its check'}`, `render(shots=[${number}])`, { kind: 'render', shot: shot.id }, shot.id)
    }
    return bitStep('takes', `${label} failed its check ${ready.length} times: change its words (set_events) or its scene drawing, then render`, ['set_events', 'compose_frame', 'render'], `set_events(shot=${number}, events=[...])`, shot.id)
  }

  const blocked = beforeBlock()
  if (blocked) return blocked.step
  const failed = failedSince(pass, (item) => item.kind === 'take' && item.for.shot === shot.id && !item.finish)
  if (failed.length >= JOB_TRIES) return fixStep('takes', `the take of ${label}`, failed, ['read_shot', 'set_events', 'set_shot'], `read_shot(shot=${number})`, shot.id)
  return codeStep('takes', takes.length ? `render ${label} again: its take is out of date or did not finish` : `render ${label}`, `render(shots=[${number}])`, { kind: 'render', shot: shot.id }, shot.id)
}

/** Whether a drive's scene filter lets a scene id through (null: every scene). */
const inScope = (scenes: readonly string[] | null | undefined, sceneId: string) => !scenes || scenes.includes(sceneId)

/** The next step of the drive, or null when halted, done up to `until`, or there is nothing left. */
export function driveNext(session: ScriptsSession, items: readonly ScriptsItem[], running: (itemId: string) => boolean, options: DriveOptions = {}): DriveStep | null {
  const drive = session.drive
  if (drive?.halted) return null
  const until = SCOPES.indexOf(drive?.until ?? 'takes')
  const within = (step: DriveStep | null) => step && SCOPES.indexOf(step.scope) <= until ? step : null

  // nothing is drawn before the script has a medium (how every picture is rendered)
  if (!session.story.medium?.trim()) {
    return within(bitStep('story', 'set the medium: how every picture is rendered, in a few words, never the light or the people', ['set_story'], 'set_story(medium="realistic photograph")'))
  }

  // the story is built one piece at a time: Bit's plan, then the World's characters, then the first scene (its shots come below)
  // a whole-script drive plans the whole story the user asked for, every scene of it in its outline, before it writes any
  const whole = wholeScript(drive)
  const outline = session.memory?.outline ?? []
  if (!session.scenes.length) {
    if (!session.memory?.plan?.length || (whole && !outline.length)) {
      const asked = session.memory?.asked?.scenes ? `, all ${session.memory.asked.scenes} scenes the user asked for` : ', every scene of the whole story the user asked for'
      return within(bitStep('story', `plan the story: its beats, the steps in order, and its outline${asked}, one line each`, ['plan'], 'plan(steps=["The World: every character, outfit, object and place", "Scene 1: where everyone starts, then its shots", "..."], scenes=[{title:"...", what:"..."}, {title:"...", what:"..."}])'))
    }
    if (!session.entities.some((entity) => entity.kind === 'character')) {
      return within(bitStep('story', 'build the World one entity at a time: every character (card, age, voice), every outfit, object and place (with its zones)', ['add_entity'], 'add_entity(kind="character", name="...", card="...", age=..., voice="...")'))
    }
    const first = outline[0]
    const what = first ? `scene 1 of ${outline.length}, "${quote(first.title)}": ${quote(first.what)}` : 'the first scene'
    return within(bitStep('story', `add ${what}: its place, time, who is present, how each starts and what they wear, its soundscape`, ['add_scene'], `add_scene(title="${first ? quote(first.title) : '...'}", place="...", present=[...], start=[...], sound="...")`))
  }
  const scenes = session.scenes.filter((scene) => inScope(drive?.scenes, scene.id))
  for (const scene of scenes) {
    if (!session.shots.some((shot) => shot.scene === scene.id)) {
      const number = session.scenes.indexOf(scene) + 1
      return within(bitStep('story', `add the shots of scene ${number}, "${scene.title}"`, ['add_shot'], `add_shot(scene=${number}, shots=[{...}, {...}])`))
    }
  }
  // the outline is written scene by scene before anything is drawn
  if (whole && session.scenes.length < outline.length) {
    const number = session.scenes.length + 1
    const next = outline[number - 1]!
    return within(bitStep(
      'story', `write scene ${number} of ${outline.length}, "${quote(next.title)}": ${quote(next.what)}, with its shots`, ['add_scene', 'add_shot'],
      `add_scene(title="${quote(next.title)}", place="...", present=[...], start=[...], sound="...") then add_shot(scene=${number}, shots=[{...}, {...}])`,
    ))
  }
  // shorter than asked: Bit is asked for more shots where the story needs them, at most MORE_SHOTS_TRIES times; never a halt
  const short = whole ? shortOfAsked(session) : []
  if (short.length && (drive?.more ?? 0) < MORE_SHOTS_TRIES) {
    return within({ ...bitStep('story', `add shots where the story needs them, inside the scenes or as new scenes: ${short.map(quote).join('; ')}`, ['add_shot', 'add_scene'], 'add_shot(scene=N, shots=[{...}, {...}])'), act: { kind: 'bit', more: true } })
  }

  // the story and World are built before this; only the drive's shots (else its scenes' shots) are drawn and rendered
  const derived = deriveScript(session, items, options)
  const ordered = [...derived.values()].filter((one) => inScope(drive?.scenes, one.scene.id) && (!drive?.shots || drive.shots.includes(one.shot.id))
    && (!drive?.shotNumbers?.length || drive.shotNumbers.includes(one.number)))
  // A shot with nothing happening in it, and the rules engine's own errors, make a shot impossible to render: Bit writes it first.
  // Pacing, plausibility, conditions and clothes are warnings the State and the page show; they never stop the drive.
  for (const one of ordered) {
    if (!one.shot.events.length) {
      return within(bitStep('story', `write what happens in shot ${one.number}: it has no events yet`, ['set_events'], `set_events(shot=${one.number}, events=[{subject:"...", verb:"...", text:"..."}])`, one.shot.id))
    }
    const problem = one.states.problems.find((found) => found.level === 'error')
    if (problem) {
      return within(bitStep('story', `fix shot ${one.number}: ${problem.message}`, ['set_events', 'set_start', 'set_shot'], `set_events(shot=${one.number}, events=[...]) // ${quote(problem.fix)}`, one.shot.id))
    }
  }

  // the cards of everyone and everything those shots show: their drawings are made from them
  const shown = new Set<string>()
  for (const one of ordered) for (const need of one.needs) shown.add(need.entity)
  const bare = [...shown].map((id) => session.entities.find((entity) => entity.id === id)).find((entity): entity is Entity => !!entity && !entity.card.trim())
  if (bare) return within(bitStep('world', `write the card of ${bare.name}: its detail, as its drawings are made from it`, ['set_entity'], `set_entity(entity="${quote(bare.name)}", card="...")`))

  // what the user stopped while this drive made it is never made again: the drive halts and says so ("Go on" makes it again)
  const stopped = stoppedByUser(session, items, derived, drive?.startedAt ?? 0)
  if (stopped) return codeStep('takes', `halt: ${stopped}`, '', { kind: 'halt', reason: stopped })

  // then shot by shot in story order: a shot whose next piece is past `until` is skipped so the later shots' earlier pieces still get
  // done; while a shot waits, the next LOOKAHEAD shots' work starts (their drawings, their frames, a take in line)
  const byId = new Map(items.map((item) => [item.id, item]))
  const pass: Pass = { session, items, byId, running, checks: checksOf(session), since: options.failedSince ?? drive?.startedAt ?? 0, started: drive?.startedAt ?? 0 }
  let waiting: DriveStep | null = null
  let ahead = 0
  for (const [at, one] of ordered.entries()) {
    if (waiting && ++ahead > LOOKAHEAD) break
    const inScene = session.shots.filter((shot) => shot.scene === one.scene.id)
    const previous = inScene[inScene.findIndex((shot) => shot.id === one.shot.id) - 1] ?? null
    const around: Around = {
      previous, previousInScope: !!previous && ordered.some((other) => other.shot.id === previous.id),
      previousNumber: (previous && derived.get(previous.id)?.number) || one.number - 1, earlier: ordered.slice(0, at),
    }
    const step = within(shotStep(pass, one, around))
    if (!step) continue
    if (step.act.kind !== 'wait') return step
    waiting ??= step
    // what the next take needs goes first: while a shot's drawings, looks or frame are being made, nothing ahead is started beside
    // them on the cards; the look-ahead resumes once its take renders
    if (step.scope === 'drawings') break
  }
  if (waiting) return waiting
  const film = within(filmStep(pass, drive, ordered, [...derived.values()]))
  if (film || !drive?.endless || !ordered.length) return film

  // a drive that keeps going: every shot has its take and the film is made, so the story goes on with its next scene
  const last = session.scenes.at(-1)!
  const number = session.scenes.length + 1
  return within(bitStep(
    'story', `write scene ${number}: the story goes on from where scene ${number - 1}, "${quote(last.title)}", ends, with its shots`, ['plan', 'add_scene', 'add_shot'],
    `add_scene(title="...", place="...", present=[...], start=[...], sound="...") then add_shot(scene=${number}, shots=[{...}, {...}])`,
  ))
}

/**
 * The last step of a drive over the script or some of its scenes: once every shot of the drive has its take, the script's chosen takes
 * are stitched in story order into one film to watch (continued shots joined without their repeated frames), unless the newest film
 * was made from exactly these takes. A drive over some shots, or one asked for the takes alone (`noFilm`), makes no film.
 */
function filmStep(pass: Pass, drive: ScriptsSession['drive'], ordered: readonly DerivedShot[], all: readonly DerivedShot[]): DriveStep | null {
  if (!ordered.length || drive?.shots || drive?.shotNumbers?.length || drive?.noFilm) return null
  const chosen = (one: DerivedShot) => one.shot.chosenTake ? pass.byId.get(one.shot.chosenTake) : undefined
  if (ordered.some((one) => !passed(chosen(one), pass.checks))) return null
  // the film holds every shot of the script that has a ready take, as the stitcher makes it
  const takes = all.map(chosen).filter((take): take is ScriptsItem => take?.state === 'ready')
  const films = pass.items.filter((item) => item.kind === 'film')
  const busyFilms = films.filter((film) => busy(film, pass.running))
  if (busyFilms.length) return waitFor('takes', 'the film', busyFilms, null)
  const newestFilm = films.reduce<ScriptsItem | null>((best, film) => (!best || film.createdAt >= best.createdAt ? film : best), null)
  const made = (newestFilm?.state === 'ready' ? (newestFilm.recipe as unknown as FilmRecipe | null)?.takes : null) ?? []
  const same = made.length === takes.length && takes.every((take, at) => made[at]?.item === take.id && made[at]?.rev === take.rev)
  if (same) return null
  const failed = failedSince(pass, (item) => item.kind === 'film')
  if (failed.length >= JOB_TRIES) return fixStep('takes', 'the film', failed, ['stitch_film'], 'stitch_film()', null)
  return codeStep('takes', 'stitch the chosen takes into the film', 'stitch_film()', { kind: 'stitch' })
}

/** Whether two items are made for the same thing: the same kind for the same entity, look, view, shot and role. */
const sameSlot = (a: ScriptsItem, b: ScriptsItem) => a.kind === b.kind && a.for.entity === b.for.entity && a.for.appearance === b.for.appearance
  && a.for.view === b.for.view && a.for.shot === b.for.shot && a.for.role === b.for.role && dressedOf(a)?.key === dressedOf(b)?.key

/**
 * The newest piece of work the user stopped since `since` (a cancel is always someone's: the item's own cancel, the AI queue's,
 * Bit's queue stop; a restart's leftover is failed, never cancelled) that nothing newer replaced, in words: "You stopped shot 3's
 * take." Null when there is none.
 */
export function stoppedByUser(session: ScriptsSession, items: readonly ScriptsItem[], derived: ReadonlyMap<string, DerivedShot>, since: number): string | null {
  // a take of a shot that was removed was stopped with its shot, not by the user
  const shots = new Set(session.shots.map((shot) => shot.id))
  const stopped = items.filter((item) => item.state === 'cancelled' && item.updatedAt >= since && (!item.for.shot || shots.has(item.for.shot))
    && !items.some((other) => other.createdAt > item.createdAt && sameSlot(other, item)))
    .sort((a, b) => b.updatedAt - a.updatedAt)[0]
  if (!stopped) return null
  const number = stopped.for.shot ? derived.get(stopped.for.shot)?.number : undefined
  const shot = number ? `shot ${number}` : 'a shot'
  if (stopped.kind === 'take') return `You stopped ${shot}'s take${stopped.finish ? ` (${stopped.label})` : ''}.`
  if (stopped.kind === 'frame') return `You stopped the ${stopped.for.role === 'last' ? 'last frame' : 'scene drawing'} of ${shot}.`
  if (stopped.kind === 'film') return 'You stopped the film.'
  if (stopped.kind === 'drawing') return `You stopped ${pictureCalled(session, stopped)}.`
  return `You stopped ${stopped.label}.`
}

/**
 * The pending note Bit reads while a drive is set: only a step that is his (the story, or a fix the code cannot make) with its call;
 * null when the code makes the next step or nothing drives, so his turn ends and the drive goes on.
 */
export function driveNote(session: ScriptsSession, items: readonly ScriptsItem[], running: (itemId: string) => boolean, options: DriveOptions = {}): string | null {
  const drive = session.drive
  if (!drive) return null
  if (drive.halted) return `The drive halted: ${drive.halted} Say what stopped it and what the user can do about it, then hand_over(note="...").`
  const next = driveNext(session, items, running, options)
  if (!next || byCode(next)) return null
  const asked = drive.goal.trim() ? ` (the user's words: "${quote(drive.goal.trim())}")` : ''
  return `You are driving as far as ${SCOPE_WORDS[drive.until]}${asked}. Not finished: ${next.step}. Make the next call: ${next.hint}. The drive makes every drawing, scene drawing, take and the film by itself: do only this step, then end your turn.`
}

/** The request the driver sends Bit for a step of his: what is unfinished, its call, and that the drive does the rest. */
export function driveRequest(session: ScriptsSession, step: DriveStep): string {
  const goal = session.drive?.goal.trim()
  return `${goal ? `Make it: "${quote(goal)}". ` : ''}The drive needs you to ${step.step}. Make the call: ${step.hint}. The drive makes the drawings, scene drawings, takes and the film itself and goes on once you end your turn: do only this, then end your turn.`
}

/** Bit's one closing turn when a drive ends by itself: tick his plan and tell the user, in two sentences, what was made or why it stopped. */
export function driveClosing(goal: string, outcome: { halted: string | null }, flags: readonly string[] = []): string {
  const asked = goal.trim() ? ` ("${quote(goal.trim())}")` : ''
  // what the drive left flagged, which his closing message says too
  const flagged = flags.length ? ` It left these flagged, say each of them to the user: ${flags.map(quote).join('; ')}.` : ''
  return outcome.halted
    ? `The drive${asked} stopped: ${quote(outcome.halted)}${flagged} Tick off what is done in your plan (plan(done=[...])), then hand_over(note="...") and tell the user in two sentences what was made and why it stopped. Use no other tool.`
    : `The drive${asked} is finished.${flagged} Tick off its steps in your plan (plan(done=[...])), then tell the user in two sentences what was made and what they can watch or change. Use no other tool.`
}

/** A drawing as what it is, for a person to read: "Ines's close-up look", "Ines's dressed look (front)", "the place picture of Bike shop". */
function pictureCalled(session: ScriptsSession, item: ScriptsItem): string {
  const entity = session.entities.find((one) => one.id === item.for.entity)
  const name = entity?.name ?? item.label
  const dressed = dressedOf(item)
  if (dressed) return dressed.view === 'face' ? `${name}'s close-up look` : `${name}'s dressed look (${dressed.view})`
  if (entity?.kind === 'place') return `the place picture of ${name}`
  if (entity?.kind === 'character') return `${name}'s ${item.for.view ?? 'front'} picture`
  return `the picture of ${name}`
}

const peopleWords = (count: number) => `${count} ${count === 1 ? 'person' : 'people'}`

/**
 * What a drive leaves flagged, in plain words with numbers: shots whose chosen take or first frame failed its people count, and the
 * shots it set to continue the take before (`continued`, the reasons it journaled).
 */
export function driveFlags(session: ScriptsSession, items: readonly ScriptsItem[], continued: readonly string[] = []): string[] {
  const flags: string[] = []
  const byId = new Map(items.map((item) => [item.id, item]))
  for (const one of deriveScript(session, items).values()) {
    const where = `scene ${one.sceneNumber} shot ${one.number}`
    const said = (what: string, item: ScriptsItem, all: readonly ScriptsItem[]) => {
      const counts = all.filter(countedOver).map((other) => other.check!.signals!.people.at(-1) ?? 0)
      const fit = item.check!.signals!.expected.max
      return `${where}${what}: ${peopleWords(item.check!.signals!.people.at(-1) ?? 0)} found where at most ${fit} ${fit === 1 ? 'fits' : 'fit'}${counts.length > 1 || (item.check!.signals!.people.length > 1) ? ', twice' : ''}`
    }
    const take = one.shot.chosenTake ? byId.get(one.shot.chosenTake) : undefined
    const shotTakes = items.filter((item) => item.kind === 'take' && item.for.shot === one.shot.id && item.state === 'ready' && !item.finish)
    if (take && countedOver(take) && shotTakes.length >= 2 && shotTakes.every(countedOver)) {
      const fit = take.check!.signals!.expected.max
      const all = ['', '', 'both', 'all three', 'all four', 'all five'][shotTakes.length] ?? `all ${shotTakes.length}`
      flags.push(`${where}: ${peopleWords(take.check!.signals!.people.at(-1) ?? 0)} where ${fit} ${fit === 1 ? 'fits' : 'fit'}, in ${all} takes`)
    } else if (take && countedOver(take)) flags.push(said('', take, shotTakes))
    else if (take && countedUnder(take) && stillWide(one.shot)) flags.push(`${where}: ${endWords(take)}`)
    const frame = one.first?.item ? byId.get(one.first.item) : undefined
    if (frame?.kind === 'frame' && countedOver(frame)) flags.push(said("'s first frame", frame, items.filter((item) => item.kind === 'frame' && item.for.shot === one.shot.id)))
  }
  // reference drawings in use whose count stayed wrong after their redo: a person in an empty room, two people in one portrait
  const slots = new Set(session.entities.flatMap((entity) => entity.appearances.flatMap((look) => look.drawings.map((drawing) => drawing.item)).filter(Boolean)))
  for (const item of items) {
    if (item.kind !== 'drawing' || item.state !== 'ready' || !countedOver(item) || !(slots.has(item.id) || dressedOf(item))) continue
    flags.push(`${pictureCalled(session, item)}: ${item.check!.problems[0] ?? 'the wrong number of people'}${item.check!.signals!.people.length > 1 ? ', twice' : ''}`)
  }
  // shorter than the user asked, after the drive asked for more shots
  for (const short of shortOfAsked(session)) flags.push(short[0]!.toUpperCase() + short.slice(1))
  return [...flags, ...continued]
}

/** A line for the State: what the drive does now, and whether it is Bit's to do. */
export function driveLine(step: DriveStep | null): string {
  if (!step) return 'That is as far as you were asked to go: the drive ends by itself.'
  return byCode(step) ? `The drive is on it (nothing for you to do): ${step.step}.` : `Not finished: ${step.step}. Make the next call: ${step.hint}`
}

/** Words that ask a drive to keep going scene after scene. */
const KEEP_GOING = /\b(keep(?:s)? going|until i (?:say )?stop|scene after scene|endless(?:ly)?|never stop|on and on|continue the story|keep (?:it )?going|go on and on|carry on(?: the story)?|without end)\b/i
/** Words that say to stop after what is asked. */
const STOP = /\b(then stop|and stop|stop after|stop there|no more scenes?|only (?:these|this|the(?:se)? (?:\w+ )?)?(?:\d+|one|two|three|four|five|six) scenes?|only (?:these|this) scenes?|just (?:these|this|(?:\d+|one|two|three|four|five) scenes?))\b/i

/** Whether the user's words (the request, the drive's goal) ask a drive to keep going and nowhere say to stop. */
export function endlessAsked(texts: readonly (string | null | undefined)[]): boolean {
  const words = texts.filter((one): one is string => !!one).join(' \n ')
  return KEEP_GOING.test(words) && !STOP.test(words)
}

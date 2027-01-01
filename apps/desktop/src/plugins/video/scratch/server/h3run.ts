import type { HubEvent } from '~/lib/events/contract'
import { subscribe } from '~/server/events/bus'
import { processSingleton } from '~/server/process-singleton'
import { allSessions, currentSessionId, getSession, onSessionAttachment, runWithSession, sessionsOn } from '~/server/workspaces/sessions'
import type { H3RecipeId, ScratchView } from '../contracts/types'
import {
  finishRun, type H3LoopMode, type H3Run, modeOf, newRun, nextRunAction, pauseRun, pruneRun, replanRun, type RunWorld, settleRun, stepRun, switchRun, wordsRequest,
} from '../domain/h3run'
import { activeOutput } from '../domain/rows'
import { takeBusy } from '../domain/view'
import { scratchService } from './instance'
import { scratchStore } from './store'

/**
 * Drives H3Test's Auto runs on the server, from the run saved beside each session (`run.json`, domain/h3run.ts). Nothing polls:
 * a take ending (`image.run`), Bit's turn ending (`agent.turn`), the hub coming back (`resync`), a tab attaching to the workspace
 * (a restart resumes here) and a step's own timer each take one look — read the session, settle the step taken, take the next one,
 * save. A slow watchdog looks at every run that is on, so a missed event can delay a run but never stop it.
 *
 * Work happens under a tab session attached to the run's workspace (the store, the agent and the jobs read the workspace from it);
 * with no tab on it the run waits, saved, and the first tab to attach carries it on.
 */

const PROFILE = 'video-scratch'
const WATCHDOG_MS = 30_000
/** How often the process heartbeat sweeps every workspace's runs (after a restart, a reload, any lost event). */
const HEARTBEAT_MS = 15_000
/** A look that failed before it could act is tried again after this long. */
const RETRY_MS = 10_000

type Driver = {
  /** Sessions known to have a run on, by workspace. */
  known: Map<string, string>
  timers: Map<string, ReturnType<typeof setTimeout>>
  /** One look at a time per session, and one more queued when a signal arrives during it. */
  chains: Map<string, Promise<void>>
  queued: Set<string>
  listening: Map<string, () => void>
  watchdog: ReturnType<typeof setInterval> | null
  detachAttach: (() => void) | null
  /** The newest module's functions: listeners registered by an older copy (a hot reload) call through this. */
  current: { kickStore: (storeId: string) => void; kick: (storeId: string, sessionId: string) => void } | null
  /** Loads the newest copy of this module and sweeps every run that is on, every HEARTBEAT_MS, for the life of the process. */
  heartbeat?: ReturnType<typeof setInterval>
  /** The agent sessions module once it loaded: a module graph broken later by an unrelated edit never stops a run. */
  agents?: AgentSessionsModule
}

type AgentSessionsModule = typeof import('~/server/agents/sessions')

/** The agent sessions module, loaded once and kept for the process. */
async function agentsModule(): Promise<AgentSessionsModule> {
  try {
    const loaded = await import('~/server/agents/sessions')
    if (loaded.agentSessions) { driver.agents = loaded; return loaded }
  } catch (error) {
    if (!driver.agents?.agentSessions) throw error
  }
  if (driver.agents?.agentSessions) return driver.agents
  throw new Error('The agent is not ready yet.')
}

const driver = processSingleton<Driver>('video.h3run.driver', () => ({
  known: new Map(), timers: new Map(), chains: new Map(), queued: new Set(), listening: new Map(), watchdog: null, detachAttach: null, current: null,
}))

/** Runs `fn` as the session's one piece of run work (looks and the agent's changes never interleave). */
function serial<T>(sessionId: string, fn: () => Promise<T>): Promise<T> {
  const before = driver.chains.get(sessionId) ?? Promise.resolve()
  const result = before.then(fn, fn)
  const tail = result.then(() => {}, () => {})
  driver.chains.set(sessionId, tail)
  void tail.then(() => { if (driver.chains.get(sessionId) === tail) driver.chains.delete(sessionId) })
  return result
}

function tabOn(storeId: string): string | null {
  return sessionsOn(storeId)[0]?.id ?? null
}

/**
 * Whether Bit works: the app's own record says so and Conductor's live session agrees (a turn running or requests waiting). A
 * record left behind by a turn that crashed or a restart never holds the loop: Conductor's word decides.
 */
async function agentBusy(agentSessions: AgentSessionsModule['agentSessions'], subjectId: string): Promise<boolean> {
  if (!agentSessions.busy(PROFILE, subjectId)) return false
  const live = await agentSessions.get(PROFILE, subjectId).catch(() => null)
  return Boolean(live?.turn?.running || live?.queued.length)
}

/** The world the run sees: each video's prompt and whether it has a finished output, the takes, what is busy. */
async function worldOf(view: ScratchView, now: number): Promise<RunWorld> {
  const { agentSessions } = await agentsModule()
  return {
    rows: view.session.rows.map((row) => ({ id: row.id, prompt: (row.words.raw ?? '').trim(), done: Boolean(activeOutput(row, view.takes)) })),
    takes: view.takes.map((take) => ({ id: take.id, rowId: take.rowId, state: take.state, error: take.error })),
    agentBusy: await agentBusy(agentSessions, view.session.id),
    rendering: view.takes.some(takeBusy),
    now,
  }
}

function schedule(storeId: string, sessionId: string, at: number | null) {
  const had = driver.timers.get(sessionId)
  if (had) clearTimeout(had)
  driver.timers.delete(sessionId)
  if (at === null) return
  driver.timers.set(sessionId, setTimeout(() => { driver.timers.delete(sessionId); driver.current?.kick(storeId, sessionId) }, Math.max(50, at - Date.now())))
}

/**
 * Saves what a look decided unless the run changed under it (the user's Stop, a replan, a switch): `base` is the run as the look
 * read or last wrote it, so a newer write always wins and the look gives up its step. True when saved.
 */
async function saveRun(sessionId: string, base: H3Run, next: H3Run): Promise<boolean> {
  let saved = false
  await scratchStore.updateRun(sessionId, (current) => {
    if (current && current.updatedAt !== base.updatedAt) return current
    saved = true
    // the recipe is the user's, changed at any time without disturbing a step (setRunRecipe keeps the time): theirs stands
    return current ? { ...next, recipe: current.recipe } : next
  })
  return saved
}

/** One look at one session's run: settle, then at most one step. Call under a tab session on its workspace. */
async function look(storeId: string, sessionId: string): Promise<void> {
  const stored = await scratchStore.run(sessionId).catch(() => null)
  if (!stored?.on) { driver.known.delete(sessionId); watch(); schedule(storeId, sessionId, null); return }
  driver.known.set(sessionId, storeId)
  watch()
  const view = await scratchService.view(sessionId)
  if (!view) { driver.known.delete(sessionId); return }
  const now = Date.now()
  const world = await worldOf(view, now)
  let run = settleRun(pruneRun(stored, world.rows), world)
  if (run.problem) run = { ...run, problem: null }
  if (run.waiting && nextRunAction(run, world).kind !== 'wait') run = { ...run, waiting: null }
  const action = nextRunAction(run, world)
  let base = stored
  /** Saves `next` over what this look read; false when the run changed meanwhile (then the look stops here). */
  const save = async (next: H3Run) => {
    const ok = await saveRun(sessionId, base, next)
    if (ok) { run = next; base = next }
    return ok
  }
  try {
    switch (action.kind) {
      case 'none': break
      case 'wait': {
        // never wait on an event alone: look again soon whatever happens, and say on the card what it waits for
        schedule(storeId, sessionId, action.until ?? now + RETRY_MS)
        const waiting = run.step ? null : world.agentBusy ? 'Bit is busy (a turn or a waiting request)' : world.rendering ? 'a render is running' : null
        if ((run.waiting ?? null) !== waiting) run = { ...run, waiting }
        break
      }
      case 'finish': await save(finishRun(run, now)); break
      case 'words': {
        const was = world.rows[action.index]!.prompt
        if (!await save(stepRun(run, { kind: 'words', rowId: action.rowId, was, at: now }, now))) break
        const { agentSessions } = await agentsModule()
        await agentSessions.send({ profileId: PROFILE, subjectId: sessionId, message: wordsRequest(run, action.index, world.rows.length, action.rowId) })
        schedule(storeId, sessionId, now + 10_000)
        break
      }
      case 'take': {
        // a video owed a fresh render reads its newest take from now on: nothing the user once chose holds it back
        const row = view.session.rows[action.index]!
        if (run.owed[row.id]?.take && row.chosenTakeId) await scratchService.change(sessionId, { kind: 'row', rowId: row.id, row: { chosenTakeId: null } })
        const takes = await scratchService.renderRow(sessionId, row.id, { recipe: run.recipe })
        const take = takes[0]
        if (!take) throw new Error(`Video ${action.index + 1} would not render.`)
        // stopped or replanned while it was being queued: the render goes again
        if (!await save(stepRun(run, { kind: 'take', rowId: row.id, takeId: take.id, at: now }, now))) await scratchService.cancelTake(sessionId, take.id).catch(() => {})
        break
      }
      case 'video': {
        if (!await save(stepRun(run, { kind: 'video', fromRowId: action.rowId, rows: world.rows.length, at: now }, now))) break
        if (modeOf(run) === 'fresh') {
          // an original of its own: video 1's start picture, references and inputs, empty words, following nothing
          const source = view.session.rows[0]!
          const added = await scratchService.change(sessionId, { kind: 'addRow', after: view.session.rows.at(-1)!.id, words: { ...structuredClone(source.words), raw: null } })
          const made = added.rows.at(-1)!
          await scratchService.change(sessionId, { kind: 'row', rowId: made.id, row: { first: source.first, media: structuredClone(source.media), linked: false } })
        } else await scratchService.continueVideo(sessionId, action.rowId)
        driver.queued.add(sessionId)
        break
      }
    }
    if (run !== base && (action.kind === 'none' || action.kind === 'wait')) await save(run)
  } catch (error) {
    // a refused step is a try: the next look counts it (settleRun) once its grace passes, or pauses with this reason
    const reason = error instanceof Error ? error.message : String(error)
    const step = run.step
    if (action.kind === 'take' || !step) {
      const tries = (run.tries[`take:${'rowId' in action ? action.rowId : ''}`] ?? 0) + 1
      await saveRun(sessionId, base, tries >= 3 ? pauseRun(run, `Auto stopped: ${reason}`, Date.now()) : { ...run, step: null, tries: { ...run.tries, [`take:${'rowId' in action ? action.rowId : ''}`]: tries }, waitUntil: Date.now() + 5_000 * 2 ** (tries - 1) })
      schedule(storeId, sessionId, Date.now() + 5_000 * 2 ** (tries - 1))
    } else schedule(storeId, sessionId, step.at + 9_000)
    console.warn(`[h3run] ${sessionId}: ${reason}`)
  }
}

/** Sessions with a look loop queued or running (module state: a reload starts afresh). */
const looping = new Set<string>()

/** Takes one look at a session's run as soon as it is free (a look asked for during one runs once after it). */
export function kickRun(storeId: string, sessionId: string): void {
  const tab = tabOn(storeId)
  if (!tab) return
  driver.queued.add(sessionId)
  if (looping.has(sessionId)) return
  looping.add(sessionId)
  void serial(sessionId, async () => {
    do {
      driver.queued.delete(sessionId)
      await runWithSession(tab, () => look(storeId, sessionId)).catch(async (error) => {
        // never a silent stop: the reason shows on the Loop card and the look is tried again shortly
        const problem = error instanceof Error ? error.message : String(error)
        console.warn(`[h3run] ${sessionId}: ${problem}`)
        await runWithSession(tab, () => scratchStore.updateRun(sessionId, (current) => current?.on ? { ...current, problem: problem.slice(0, 300) } : current)).catch(() => {})
        schedule(storeId, sessionId, Date.now() + RETRY_MS)
      })
    } while (driver.queued.has(sessionId))
  }).finally(() => looping.delete(sessionId))
}

/** Looks at every run that is on in a workspace (after a restart: found by reading its H3Tests). */
async function kickStore(storeId: string): Promise<void> {
  const tab = tabOn(storeId)
  if (!tab) return
  listen(storeId)
  const ids = await runWithSession(tab, async () => {
    try {
      const tests = (await scratchStore.sessions()).filter((session) => session.kind === 'test')
      const on = await Promise.all(tests.map(async (session) => (await scratchStore.run(session.id).catch(() => null))?.on ? session.id : null))
      return on.filter((id): id is string => id !== null)
    } catch {
      return []
    }
  })
  for (const id of ids) kickRun(storeId, id)
}

/** Follows the workspace's events: a take ending or a turn of Bit's ending moves the runs on. */
function listen(storeId: string) {
  if (driver.listening.has(storeId)) return
  const result = subscribe(`workspace:${storeId}`, undefined, (event: HubEvent) => {
    try {
      if (event.topic === 'image.run') {
        const job = event.payload as { running: boolean }
        if (!job.running) for (const [id, store] of driver.known) if (store === storeId) driver.current?.kick(storeId, id)
      } else if (event.topic === 'agent.turn') {
        const payload = event.payload as { sessionId: string; turn: { running: boolean } | null; queued: unknown[] }
        const subject = payload.sessionId.startsWith(`${PROFILE}:`) ? payload.sessionId.slice(PROFILE.length + 1) : null
        if (subject && !payload.turn?.running && !payload.queued.length && driver.known.has(subject)) {
          // the turn's grant may be revoked a moment after the event: look again shortly so a still-busy read never stalls the run
          driver.current?.kick(storeId, subject)
          setTimeout(() => driver.current?.kick(storeId, subject), 2_000)
        }
      } else if (event.topic === 'resync') void driver.current?.kickStore(storeId)
    } catch { /* a listener never throws: the bus would drop it */ }
  })
  driver.listening.set(storeId, result.unsubscribe)
}

/** The watchdog runs only while some run is on (a look that finds a run off forgets it). */
function watch() {
  if (driver.known.size && !driver.watchdog) driver.watchdog = setInterval(() => { for (const [id, store] of driver.known) driver.current?.kick(store, id) }, WATCHDOG_MS)
  if (!driver.known.size && driver.watchdog) { clearInterval(driver.watchdog); driver.watchdog = null }
}

/**
 * The process heartbeat: started once a tab is on some workspace and kept for the process. Each beat imports this module afresh
 * (so a reloaded copy takes over) and sweeps: every H3Test whose loop is on gets a look. Nothing else has to load the driver.
 */
function heartbeat() {
  if (!driver.heartbeat) {
    driver.heartbeat = setInterval(() => { void import('./h3run').then((fresh) => fresh.sweep()).catch((error) => console.warn('[h3run] heartbeat:', error)) }, HEARTBEAT_MS)
    ;(driver.heartbeat as { unref?: () => void }).unref?.()
  }
}

/** Every workspace a tab is on: every loop that is on gets a look. */
export function sweep(): void {
  driver.current = { kick: kickRun, kickStore: (storeId) => { void kickStore(storeId).catch(() => {}) } }
  for (const storeId of new Set(allSessions().map((tab) => tab.storeId).filter((id): id is string => Boolean(id)))) void kickStore(storeId).catch(() => {})
}

function start() {
  driver.current = { kick: kickRun, kickStore: (storeId) => { void kickStore(storeId).catch(() => {}) } }
  if (!driver.detachAttach) driver.detachAttach = onSessionAttachment((_tab, storeId) => { if (storeId) { heartbeat(); driver.current?.kickStore(storeId) } })
  if (allSessions().some((tab) => tab.storeId)) heartbeat()
  if (driver.watchdog) { clearInterval(driver.watchdog); driver.watchdog = null }
  watch()
  // a process that just started (or a module reloaded) picks up the runs of every workspace a tab is on
  for (const storeId of new Set(allSessions().map((tab) => tab.storeId).filter((id): id is string => Boolean(id)))) void kickStore(storeId).catch(() => {})
}
start()

// ---- what Bit's tools and the page call (in a request: the workspace is the caller's) ------------------------------------------

function storeNow(): string {
  const storeId = getSession(currentSessionId() ?? '')?.storeId
  if (!storeId) throw new Error('No workspace is open.')
  return storeId
}

const DEFAULT_RECIPE: H3RecipeId = 'turbo'

/** Auto on (with the plan it is given) or off. Off: what renders finishes; Bit's turn is left alone. */
export async function setRunOn(sessionId: string, on: boolean, plan: { goal?: string; shots?: number | null; beats?: readonly string[]; recipe?: H3RecipeId; mode?: H3LoopMode; notes?: Record<string, string> } = {}): Promise<H3Run> {
  const storeId = storeNow()
  // written at once, never behind a look: a look that is mid-step sees the change and gives its step up
  const run = await scratchStore.updateRun(sessionId, (current) => switchRun(current ?? newRun({ recipe: plan.recipe ?? DEFAULT_RECIPE, mode: plan.mode, now: Date.now() }), on, Date.now(), plan))
  listen(storeId)
  if (on) { driver.known.set(sessionId, storeId); kickRun(storeId, sessionId) } else { driver.known.delete(sessionId); schedule(storeId, sessionId, null) }
  watch()
  return run!
}

/**
 * Replans from video `from` (0-based): it and the videos after it (to `to`) owe a fresh render, their words written again when
 * there is feedback or `rewrite`; finished videos above it stay. A render of a video in the range stops. Auto switches on.
 */
export async function replanRunFrom(sessionId: string, input: { from: number; to?: number; feedback?: string; rewrite?: boolean; beats?: readonly string[]; recipe?: H3RecipeId }): Promise<H3Run> {
  const storeId = storeNow()
  const view = await scratchService.view(sessionId)
  if (!view) throw new Error('This session no longer exists.')
  const rows = view.session.rows.map((row) => ({ id: row.id, prompt: (row.words.raw ?? '').trim(), done: Boolean(activeOutput(row, view.takes)) }))
  let cancel: string | null = null
  const run = await scratchStore.updateRun(sessionId, (current) => {
    const base = current ?? newRun({ recipe: input.recipe ?? DEFAULT_RECIPE, now: Date.now() })
    const done = replanRun(input.recipe ? { ...base, recipe: input.recipe } : base, rows, input, Date.now())
    cancel = done.cancel
    return done.run
  })
  // a render of a video being replanned is stopped, and so is any other render below the replanned video
  const below = new Set(rows.slice(input.from).map((row) => row.id))
  for (const take of view.takes) if (takeBusy(take) && take.rowId && (below.has(take.rowId) || take.id === cancel)) await scratchService.cancelTake(sessionId, take.id).catch(() => {})
  listen(storeId)
  driver.known.set(sessionId, storeId)
  watch()
  kickRun(storeId, sessionId)
  return run!
}

export async function runOf(sessionId: string): Promise<H3Run | null> {
  return await scratchStore.run(sessionId)
}

/** Makes sure a run that is on is being driven (the page calls it as it reads the session): one look now. */
export function ensureRun(sessionId: string): void {
  const storeId = getSession(currentSessionId() ?? '')?.storeId
  if (!storeId) return
  listen(storeId)
  driver.known.set(sessionId, storeId)
  watch()
  kickRun(storeId, sessionId)
}

/**
 * The recipe the loop renders with is the one the user picked last (the page's recipe, the Send dialog, Auto): saved on the run,
 * made if there is none yet, without touching its time, so a step under way carries on and the next render uses it.
 */
export async function setRunRecipe(sessionId: string, recipe: H3RecipeId): Promise<void> {
  await scratchStore.updateRun(sessionId, (current) => current ? (current.recipe === recipe ? current : { ...current, recipe }) : newRun({ recipe, now: Date.now() }))
}

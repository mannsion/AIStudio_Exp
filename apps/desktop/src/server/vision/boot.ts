import type { VisionPipeline, VisionStatus } from '../../../../../infrastructure/vision/contracts/api'
import type { VisionBoot } from '../../lib/vision/types'
import type { VisionClient } from './client'
import type { VisionPolicy } from './config'

/**
 * The boot sequence behind the app's vision gate, one state machine per process producing `VisionBoot`: off (vision is
 * disabled here, or no engine exists), downloading (Weightroom fetches the `vision` model group), preparing (the service
 * converts, loads and warms up the active engine's pipeline), ready or failed with a sentence. It polls only while it boots,
 * and every change goes out as `vision.boot` (the browser never polls). `retry` starts over.
 */
export type BootModelRow = { title: string; state: string; progress: { bytesDone: number; bytesTotal: number | null } | null; error: string | null }
export type BootModels = {
  /** The `vision` model group's files as the models gate reports them. */
  status(): Promise<{ ready: boolean; issues: { message: string }[]; models: BootModelRow[] }>
  /** Has Weightroom fetch what is missing (the gate admits one start at a time). */
  start(): Promise<unknown>
}

export type BootDeps = {
  client: VisionClient
  models: BootModels
  policy(): Promise<VisionPolicy>
  enabled(): Promise<boolean>
  engine(): Promise<{ id: string; pipeline: VisionPipeline } | null>
  publish(boot: VisionBoot): void
  now(): number
}

/** The machine's state: kept in a process singleton so every copy of this module (a hot reload) sees one run. */
export type BootStore = { state: VisionBoot | null; generation: number; running: Promise<void> | null }
export const newBootStore = (): BootStore => ({ state: null, generation: 0, running: null })

const CHECKING: VisionBoot = { state: 'preparing', detail: 'Checking the vision service', progress: null }
const message = (error: unknown) => error instanceof Error && error.message ? error.message : 'Getting vision ready failed.'
const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms))
/** A download the library never started (rows still missing this long after the start) is a failure, not a wait. */
const DOWNLOAD_START_MS = 30_000

export function createVisionBoot(deps: BootDeps, store: BootStore = newBootStore()) {
  const stale = (generation: number) => generation !== store.generation
  function set(generation: number, next: VisionBoot) {
    if (stale(generation) || JSON.stringify(store.state) === JSON.stringify(next)) return
    store.state = next
    deps.publish(next)
  }

  /** Waits until the vision model files are present; false when the run ended (failed, or a newer run took over). */
  async function fetchModels(generation: number, policy: VisionPolicy): Promise<boolean> {
    let started = false
    let idleSince: number | null = null
    for (;;) {
      if (stale(generation)) return false
      const status = await deps.models.status()
      if (stale(generation)) return false
      if (status.issues.length) { set(generation, { state: 'failed', error: status.issues[0].message }); return false }
      if (status.ready) return true
      // a run asks once for what is missing, and again for a download that failed before it (a retry tries it again)
      const failed = status.models.find((row) => row.state === 'failed')
      if (!started && (failed || status.models.some((row) => row.state === 'missing'))) { started = true; idleSince = deps.now(); await deps.models.start(); continue }
      if (failed) { set(generation, { state: 'failed', error: `${failed.title}: ${failed.error ?? 'The download failed.'}` }); return false }
      const working = status.models.filter((row) => row.state === 'downloading' || row.state === 'waiting' || row.state === 'paused')
      if (working.length) idleSince = null
      else if (started && idleSince !== null && deps.now() - idleSince > DOWNLOAD_START_MS) {
        set(generation, { state: 'failed', error: 'The model library did not start downloading the vision models.' })
        return false
      }
      const counted = status.models.filter((row) => row.progress)
      const bytesDone = counted.reduce((sum, row) => sum + row.progress!.bytesDone, 0)
      set(generation, {
        state: 'downloading',
        detail: working[0] ? `Getting ${working[0].title}` : 'Getting the vision models',
        progress: counted.length ? { bytesDone, bytesTotal: counted.every((row) => row.progress!.bytesTotal !== null) ? counted.reduce((sum, row) => sum + row.progress!.bytesTotal!, 0) : null } : null,
      })
      await sleep(policy.bootPollMs)
    }
  }

  /** Gives the service the engine's pipeline and follows it until it is ready. */
  async function prepare(generation: number, policy: VisionPolicy, engine: { id: string; pipeline: VisionPipeline }) {
    let expected: string | null = null
    let silentSince: number | null = null
    for (;;) {
      if (stale(generation)) return
      let status: VisionStatus
      try {
        status = await deps.client.status()
        silentSince = null
        // once at the start (it changes nothing when the service already runs it), and again if the service forgot it
        if (expected === null || status.state === 'idle') {
          status = await deps.client.putPipeline(engine.pipeline)
          expected = status.pipeline?.hash ?? expected ?? ''
        }
      } catch (error) {
        silentSince ??= deps.now()
        if (deps.now() - silentSince > policy.readyWaitMs) return set(generation, { state: 'failed', error: message(error) })
        set(generation, { state: 'preparing', detail: 'Waiting for the vision service', progress: null })
        await sleep(policy.bootPollMs)
        continue
      }
      if (stale(generation)) return
      const current = expected ? status.pipeline?.hash === expected : status.pipeline?.id === engine.pipeline.id
      if (status.state === 'failed') return set(generation, { state: 'failed', error: status.error ?? 'The vision service could not prepare its models.' })
      if (status.state === 'ready' && current) return set(generation, { state: 'ready', engine: engine.id, device: status.device.name })
      set(generation, { state: 'preparing', detail: status.detail ?? 'Preparing the vision models', progress: status.progress })
      await sleep(policy.bootPollMs)
    }
  }

  async function run(generation: number) {
    set(generation, CHECKING)
    const [policy, enabled, engine] = await Promise.all([deps.policy(), deps.enabled(), deps.engine()])
    if (!enabled) return set(generation, { state: 'off', reason: 'Vision is turned off on this machine.' })
    if (!engine) return set(generation, { state: 'off', reason: 'No vision engine is set up.' })
    if (!await fetchModels(generation, policy)) return
    await prepare(generation, policy, engine)
  }

  /** Starts a run (the newest wins; an older one ends at its next step). */
  function start() {
    const generation = ++store.generation
    store.state = null
    store.running = run(generation).catch((error) => set(generation, { state: 'failed', error: message(error) }))
  }

  return {
    /** The current state; the first call starts the sequence. */
    current(): VisionBoot {
      if (!store.running) start()
      return store.state ?? CHECKING
    },
    /** Starts over from the beginning (after a failure, or when the settings changed). */
    retry(): VisionBoot {
      start()
      return store.state ?? CHECKING
    },
    /** Resolves when the current run has ended (ready, off or failed). */
    settled: () => store.running ?? Promise.resolve(),
  }
}

export type VisionBootMachine = ReturnType<typeof createVisionBoot>

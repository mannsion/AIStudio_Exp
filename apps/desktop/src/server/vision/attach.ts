import type { VisionPipeline, VisionResult } from '../../../../../infrastructure/vision/contracts/api'
import type { PictureMetadata, PictureRef, StoredPicture } from '../../lib/pictures/types'
import { VISION_PICTURE, visionPathOf, type VisionRecord, type VisionState } from '../../lib/vision/types'
import { cleanStorePath, type FileStore } from '../storage/file-store'
import type { VisionAnalyzeOptions, VisionClient } from './client'
import type { VisionPolicy } from './config'

/**
 * Attaching vision to pictures: each one's `VisionRecord` is kept in the picture's own metadata (`vision`, through the
 * picture registry, src/server/pictures), written `pending` when its analysis starts and `ready`, `failed` or `unavailable`
 * when it ends, announced as `vision.attached` (and `picture.changed` by the registry). A path no plugin owns as a picture
 * is skipped. Old `<path>.vision.json` files are folded into the record when read. The step never throws and never fails what called it: the record says what happened. Analyses run through a per-process queue
 * (`policies.vision.concurrency`, one at a time by default).
 */
export type VisionItem = { store: FileStore; path: string; bytes?: Uint8Array }
export type VisionAttachOptions = { signal?: AbortSignal; workspaceId?: string }
export type VisionAnalyzeInput = VisionAnalyzeOptions & { contentType?: string }

export type VisionDeps = {
  client: VisionClient
  policy(): Promise<VisionPolicy>
  /** Whether vision runs on this machine (app/services `vision` is not disabled). */
  enabled(): Promise<boolean>
  /** The active vision engine's id and pipeline, or null when none is declared. */
  engine(): Promise<{ id: string; pipeline: VisionPipeline } | null>
  /** The open workspace's id for the request in progress, or null. */
  workspaceId(): string | null
  announce(workspaceId: string, event: { path: string; state: VisionState }): void
  /** The picture at a store path (the picture registry), or null when no plugin owns it. */
  locate(path: string): PictureRef | null
  /** The picture's metadata, or null when it is gone. */
  metadata(store: FileStore, ref: PictureRef): Promise<PictureMetadata | null>
  /** Merges into the picture's record; false when it is gone. */
  update(store: FileStore, ref: PictureRef, patch: Partial<StoredPicture>, workspaceId: string | null): Promise<boolean>
  now(): number
}

/** The queue of analyses in this process: how many run and who waits for a slot. */
export type VisionQueue = { running: number; waiting: (() => void)[] }
export const newVisionQueue = (): VisionQueue => ({ running: 0, waiting: [] })

/** A record is a small JSON document; a result with many people and outlines stays far below this. */
const RECORD_MAX_BYTES = 16 * 1024 * 1024
/** The largest picture read back from a store for analysis (the service has its own limit). */
const PICTURE_MAX_BYTES = 256 * 1024 * 1024
const STATES: readonly string[] = ['pending', 'ready', 'failed', 'unavailable']
export const VISION_OFF = 'Vision is turned off on this machine.'
export const VISION_STALE = 'The analysis did not finish.'

const message = (error: unknown) => error instanceof Error && error.message ? error.message : 'The analysis failed.'

/** The picture's media type from its first bytes, else from its name (png when neither tells). */
export function pictureType(bytes: Uint8Array, path = ''): string {
  if (bytes[0] === 0x89 && bytes[1] === 0x50) return 'image/png'
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return 'image/jpeg'
  if (bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[8] === 0x57 && bytes[9] === 0x45) return 'image/webp'
  const extension = /\.(\w+)$/.exec(path)?.[1]?.toLowerCase()
  return extension === 'jpg' || extension === 'jpeg' ? 'image/jpeg' : extension === 'webp' ? 'image/webp' : 'image/png'
}

/** Waits `ms`, throwing the signal's reason when it aborts first. */
function pause(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason)
    const timer = setTimeout(() => { signal?.removeEventListener('abort', stop); resolve() }, ms)
    const stop = () => { clearTimeout(timer); reject(signal!.reason) }
    signal?.addEventListener('abort', stop, { once: true })
  })
}

export function createVision(deps: VisionDeps, queue: VisionQueue = newVisionQueue()) {
  /** Where an unowned path was last reported, so a plugin that has not registered its pictures is told once. */
  let reported = false

  /** Runs `work` when a slot is free: at most `policies.vision.concurrency` at once, the rest in order. */
  async function slot<T>(signal: AbortSignal | undefined, work: () => Promise<T>): Promise<T> {
    signal?.throwIfAborted()
    const limit = Math.max(1, (await deps.policy()).concurrency)
    if (queue.running < limit) queue.running++
    else await new Promise<void>((resolve, reject) => {
      // a slot is handed over on release (running stays counted), so a newcomer never overtakes the queue
      const turn = () => { signal?.removeEventListener('abort', leave); resolve() }
      const leave = () => { const at = queue.waiting.indexOf(turn); if (at >= 0) queue.waiting.splice(at, 1); reject(signal!.reason) }
      queue.waiting.push(turn)
      signal?.addEventListener('abort', leave, { once: true })
    })
    try { return await work() }
    finally { const next = queue.waiting.shift(); if (next) next(); else queue.running-- }
  }

  /** Waits (within `policies.vision.readyWaitMs`) for the service to be ready; null when it is, else why it is not. */
  async function waitReady(engine: { pipeline: VisionPipeline }, policy: VisionPolicy, signal?: AbortSignal): Promise<string | null> {
    const deadline = deps.now() + policy.readyWaitMs
    let reason = 'The vision service is not running.'
    for (;;) {
      try {
        const status = await deps.client.status()
        if (status.state === 'ready') return null
        if (status.state === 'failed') return status.error ?? 'The vision service could not prepare its models.'
        // a restarted service has no pipeline until it is given one
        if (status.state === 'idle') await deps.client.putPipeline(engine.pipeline)
        reason = 'The vision service was not ready in time.'
      } catch (error) { reason = message(error) }
      const wait = Math.min(policy.bootPollMs, deadline - deps.now())
      if (wait <= 0) return reason
      await pause(wait, signal)
    }
  }

  async function attachOne(item: VisionItem, options: VisionAttachOptions, workspaceId: string | null) {
    if (!VISION_PICTURE.test(item.path)) return
    let path: string
    try { path = cleanStorePath(item.path) } catch { return }
    const ref = deps.locate(path)
    if (!ref) {
      if (!reported) { reported = true; console.warn(`Vision skipped ${path}: no plugin keeps a picture there.`) }
      return
    }
    const save = async (record: VisionRecord) => {
      try {
        if (await deps.update(item.store, ref, { vision: record }, workspaceId) && workspaceId) deps.announce(workspaceId, { path, state: record.state })
      } catch { /* the store went away (a closed workspace): the picture stays without a record */ }
    }
    let engineId = ''
    let started = false
    try {
      await slot(options.signal, async () => {
        const [policy, enabled, engine] = await Promise.all([deps.policy(), deps.enabled(), deps.engine()])
        engineId = engine?.id ?? ''
        if (!enabled || !engine) return save({ version: 1, state: 'unavailable', at: deps.now(), reason: enabled ? 'No vision engine is set up.' : VISION_OFF })
        started = true
        await save({ version: 1, state: 'pending', at: deps.now(), engine: engine.id })
        const bytes = item.bytes ?? await item.store.read(path, PICTURE_MAX_BYTES)
        if (!bytes) return save({ version: 1, state: 'failed', at: deps.now(), engine: engine.id, error: 'The picture could not be read.' })
        const notReady = await waitReady(engine, policy, options.signal)
        if (notReady) return save({ version: 1, state: 'unavailable', at: deps.now(), reason: notReady })
        const result = await deps.client.analyze(bytes, pictureType(bytes, path), { signal: options.signal, timeoutMs: policy.analyzeTimeoutMs })
        await save({ version: 1, state: 'ready', at: deps.now(), engine: engine.id, result })
      })
    } catch (error) {
      // a picture that never got its turn has no record to settle; one that started must not stay pending
      if (started) await save({ version: 1, state: 'failed', at: deps.now(), engine: engineId, error: options.signal?.aborted ? 'The analysis was stopped.' : message(error) })
    }
  }

  /** Analyses and records every picture (`.png/.jpg/.jpeg/.webp`); resolves when all are written. Never throws. */
  async function attachVision(items: readonly VisionItem[], options: VisionAttachOptions = {}): Promise<void> {
    try {
      let workspaceId = options.workspaceId ?? null
      if (!workspaceId) { try { workspaceId = deps.workspaceId() } catch { workspaceId = null } }
      await Promise.all(items.map((item) => attachOne(item, options, workspaceId).catch(() => {})))
    } catch { /* never fails its caller */ }
  }

  /** The same, not awaited: for uploads and imports that do not wait for their pictures. */
  function queueVision(items: readonly VisionItem[], options: VisionAttachOptions = {}): void {
    void attachVision(items, options)
  }

  /** The old sidecar `<path>.vision.json` as a record, or null when there is none or it is unreadable. */
  async function readSidecar(store: FileStore, path: string): Promise<VisionRecord | null> {
    try {
      const bytes = await store.read(visionPathOf(path), RECORD_MAX_BYTES)
      if (!bytes) return null
      const record = JSON.parse(new TextDecoder().decode(bytes)) as VisionRecord
      return record?.version === 1 && STATES.includes(record.state) ? record : null
    } catch { return null }
  }

  /**
   * The picture's record (its metadata's `vision`), or null when it has none. A record that is only in an old sidecar is
   * moved into the metadata and the sidecar deleted. A pending record older than `policies.vision.pendingStaleMs` reads as failed.
   */
  async function readVision(store: FileStore, path: string): Promise<VisionRecord | null> {
    try {
      const clean = cleanStorePath(path)
      const ref = deps.locate(clean)
      if (!ref) return null
      let record = (await deps.metadata(store, ref))?.vision ?? null
      if (!record) {
        record = await readSidecar(store, clean)
        if (record && await deps.update(store, ref, { vision: record }, deps.workspaceId())) await store.remove(visionPathOf(clean)).catch(() => 0)
      }
      if (!record) return null
      if (record.state === 'pending' && deps.now() - record.at > (await deps.policy()).pendingStaleMs) {
        return { version: 1, state: 'failed', at: record.at, engine: record.engine, error: VISION_STALE }
      }
      return record
    } catch { return null }
  }

  /** A picture's analysis without storing it. Waits its turn and for a starting service; throws a plain sentence. */
  async function analyzePicture(bytes: Uint8Array, options: VisionAnalyzeInput = {}): Promise<VisionResult> {
    const [policy, enabled, engine] = await Promise.all([deps.policy(), deps.enabled(), deps.engine()])
    if (!enabled) throw new Error(VISION_OFF)
    if (!engine) throw new Error('No vision engine is set up.')
    return slot(options.signal, async () => {
      const notReady = await waitReady(engine, policy, options.signal)
      if (notReady) throw new Error(notReady)
      return deps.client.analyze(bytes, options.contentType ?? pictureType(bytes), { signal: options.signal, timeoutMs: options.timeoutMs ?? policy.analyzeTimeoutMs, analyzers: options.analyzers })
    })
  }

  return { attachVision, queueVision, readVision, analyzePicture }
}

export type Vision = ReturnType<typeof createVision>

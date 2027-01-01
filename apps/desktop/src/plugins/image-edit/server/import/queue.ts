import type { JudgeRecord, PictureRef, StoredPicture } from '~/lib/pictures/types'
import { pictureKey } from '~/lib/pictures/types'
import type { AppPolicies } from '~/lib/policies/schema'
import { publish } from '~/server/events/bus'
import { judgePicture } from '~/server/judging/picture'
import { updatePicture } from '~/server/pictures'
import { readPolicies } from '~/server/policies/store'
import { processSingleton } from '~/server/process-singleton'
import { StorageLockedError, type FileStore } from '~/server/storage/file-store'
import { attachVision } from '~/server/vision'
import { activeWorkspace, beforeWorkspaceChange } from '~/server/workspaces/session'
import { importPictureFile, type ImportQueueState } from '../../contracts/import'
import { importRef } from '../../domain/import'
import { importStore, type ImportStore } from './store'

/**
 * The import queue. A saved picture waits as `pending`; for each one, vision and the picture judge both run (at most
 * `policies.import.concurrency` pictures at a time per workspace, oldest first), and when both have answered (ready,
 * failed or unavailable: neither blocks the import) it becomes `imported`. An error that stops the work (the file is
 * gone, the record cannot be written) makes it `failed`, with Retry. The queue captures the request's store, policies and
 * workspace id, so it goes on after the request returned; closing the workspace stops the runs and leaves the pictures
 * `pending`, which `resume` picks up when the page opens again (also after a restart). Stopping by the user makes them `failed`.
 */
export type ImportJobDeps = {
  store: ImportStore
  workspaceId(): string
  policies(): Promise<AppPolicies>
  vision(items: { store: FileStore; path: string; bytes: Uint8Array }[], options: { workspaceId: string; signal: AbortSignal }): Promise<void>
  judge(png: Uint8Array, options: { workspaceId: string; signal: AbortSignal }): Promise<JudgeRecord>
  /** Writes into a picture's stored block through the picture registry. */
  patch(store: ImportStore, ref: PictureRef, patch: Partial<StoredPicture>): Promise<boolean>
  announce(workspaceId: string, key: string): void
  now(): number
}

const CLOSED = 'The workspace closed.'
const STOPPED = 'Stopped.'

type Queue = {
  id: string
  store: ImportStore
  policies: AppPolicies
  waiting: string[]
  running: Map<string, AbortController>
  watchers: Set<() => void>
}

const message = (error: unknown) => error instanceof Error && error.message ? error.message : 'The import failed.'

export function createImportJobs(deps: ImportJobDeps, queues: Map<string, Queue> = new Map()) {
  async function queueOf(): Promise<Queue> {
    const policies = await deps.policies()
    const [store, id] = await Promise.all([deps.store.capture(policies), Promise.resolve(deps.workspaceId())])
    let queue = queues.get(id)
    if (!queue) queues.set(id, queue = { id, store, policies, waiting: [], running: new Map(), watchers: new Set() })
    queue.store = store
    queue.policies = policies
    return queue
  }
  const settle = (queue: Queue) => { for (const watcher of [...queue.watchers]) watcher() }

  /** Vision and the judge on one picture; resolves when both have answered. */
  async function look(queue: Queue, id: string, signal: AbortSignal) {
    const png = await queue.store.readImage(id)
    if (!png) throw new Error('The picture file is missing.')
    const ref = importRef(id)
    const note = () => deps.announce(queue.id, pictureKey(ref))
    const seeing = deps.vision([{ store: queue.store.files, path: importPictureFile(id), bytes: png }], { workspaceId: queue.id, signal })
    const judging = (async () => {
      await deps.patch(queue.store, ref, { judge: { state: 'pending', at: deps.now() } })
      note()
      const limit = AbortSignal.any([signal, AbortSignal.timeout(queue.policies.import.judgeTimeoutMs)])
      let record: JudgeRecord
      try { record = await deps.judge(png, { workspaceId: queue.id, signal: limit }) } catch (error) {
        if (signal.aborted) throw error
        record = { state: 'failed', at: deps.now(), error: limit.aborted ? 'The judge did not answer in time.' : message(error) }
      }
      if (!await deps.patch(queue.store, ref, { judge: record })) throw new Error('The picture is gone.')
      note()
    })()
    await Promise.all([seeing, judging])
    signal.throwIfAborted()
  }

  async function run(queue: Queue, id: string) {
    const controller = new AbortController()
    queue.running.set(id, controller)
    try {
      const record = await queue.store.get(id)
      if (record?.status === 'pending') {
        await look(queue, id, controller.signal)
        await queue.store.setStatus(id, 'imported')
        deps.announce(queue.id, pictureKey(importRef(id)))
      }
    } catch (error) {
      // a closed workspace leaves the picture pending for the next open; anything else stops it
      if (controller.signal.reason !== CLOSED) {
        const why = controller.signal.aborted ? STOPPED : message(error)
        await queue.store.setStatus(id, 'failed', why).catch(() => {})
      }
    } finally {
      queue.running.delete(id)
      settle(queue)
      pump(queue)
    }
  }

  function pump(queue: Queue) {
    const limit = Math.max(1, queue.policies.import.concurrency)
    while (queue.running.size < limit && queue.waiting.length) {
      const id = queue.waiting.shift()!
      // reserved before it starts, so the loop cannot start the same one twice
      void run(queue, id)
    }
    if (!queue.waiting.length && !queue.running.size) settle(queue)
  }

  const known = (queue: Queue, id: string) => queue.waiting.includes(id) || queue.running.has(id)

  async function stateOf(queue: Queue): Promise<ImportQueueState> {
    const list = await queue.store.list()
    return {
      waiting: queue.waiting.length, running: queue.running.size,
      pending: list.filter((item) => item.status === 'pending').length, failed: list.filter((item) => item.status === 'failed').length,
    }
  }

  return {
    /** Queues pictures (already saved as pending) and starts the queue. */
    async enqueue(ids: readonly string[]): Promise<void> {
      const queue = await queueOf()
      for (const id of ids) if (!known(queue, id)) queue.waiting.push(id)
      pump(queue)
    },
    /** Failed pictures go back to the queue. */
    async retry(ids: readonly string[]): Promise<void> {
      const queue = await queueOf()
      const again = await queue.store.retry(ids)
      for (const id of again) if (!known(queue, id)) queue.waiting.push(id)
      pump(queue)
    },
    /** Picks up pictures a restart or a closed workspace left pending. */
    async resume(): Promise<void> {
      const queue = await queueOf()
      for (const id of await queue.store.pending()) if (!known(queue, id)) queue.waiting.push(id)
      pump(queue)
    },
    /** Stops waiting and running pictures (these ids, or all): they become failed ("Stopped.") and can be retried. Answers how many. */
    async cancel(ids?: readonly string[]): Promise<number> {
      const queue = await queueOf()
      const wanted = (id: string) => !ids || ids.includes(id)
      const waiting = queue.waiting.filter(wanted)
      queue.waiting = queue.waiting.filter((id) => !wanted(id))
      for (const id of waiting) await queue.store.setStatus(id, 'failed', STOPPED).catch(() => {})
      let stopped = waiting.length
      for (const [id, controller] of queue.running) if (wanted(id)) { controller.abort(STOPPED); stopped++ }
      settle(queue)
      return stopped
    },
    state: async () => stateOf(await queueOf()),
    /** Waits until nothing waits or runs, `ms` passed, or `signal` aborted; answers the state then. */
    async idle(ms: number, signal?: AbortSignal): Promise<ImportQueueState> {
      const queue = await queueOf()
      const busy = () => queue.waiting.length > 0 || queue.running.size > 0
      if (busy() && !signal?.aborted) {
        await new Promise<void>((resolve) => {
          const done = () => { if (busy() && !signal?.aborted) return; clearTimeout(timer); queue.watchers.delete(done); signal?.removeEventListener('abort', done); resolve() }
          const timer = setTimeout(() => { queue.watchers.delete(done); signal?.removeEventListener('abort', done); resolve() }, ms)
          queue.watchers.add(done)
          signal?.addEventListener('abort', done, { once: true })
        })
      }
      return stateOf(queue)
    },
    /** The workspace closed or locked: stop its runs (the pictures stay pending). */
    async cancelAll(_reason = CLOSED, workspaceId?: string): Promise<void> {
      const stopped = [...queues.values()].filter((queue) => !workspaceId || queue.id === workspaceId)
      for (const queue of stopped) {
        queue.waiting = []
        for (const controller of queue.running.values()) controller.abort(CLOSED)
        settle(queue)
      }
    },
  }
}

export type ImportJobs = ReturnType<typeof createImportJobs>

export const importJobs = createImportJobs({
  store: importStore,
  workspaceId: () => {
    const active = activeWorkspace()
    if (!active) throw new StorageLockedError('No workspace is open.')
    return active.storeId
  },
  policies: readPolicies,
  vision: (items, options) => attachVision(items, options),
  judge: (png, options) => judgePicture(png, { ...options, purpose: 'Image import' }),
  patch: async (store, ref, patch) => updatePicture(store.files, ref, patch),
  announce: (workspaceId, key) => { publish(`workspace:${workspaceId}`, 'picture.changed', { key }) },
  now: Date.now,
}, processSingleton('import.queues', () => new Map<string, Queue>()))

beforeWorkspaceChange((storeId) => importJobs.cancelAll(CLOSED, storeId))

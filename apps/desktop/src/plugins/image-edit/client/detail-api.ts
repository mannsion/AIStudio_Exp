import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { applying } from '~/lib/query-scope'
import type { ImageJob } from '~/lib/image-runs/types'
import type { PictureRef } from '~/lib/pictures/types'
import type { DetailPicture, DetailTarget } from '~/lib/plugins/capabilities/image-detail'
import { withTabSession } from '~/lib/session/tab-session'
import {
  DETAIL_SESSIONS, detailFolder, detailReferenceUrl as referenceUrl, detailVersionUrl as versionUrl,
  type DetailQueueState, type DetailRequest, type DetailSession, type DetailSessionSummary,
} from '~/plugins/image-edit/contracts/detail'

/** Server functions and queries for Image › Edit › Detail (src/plugins/image-edit/server/detail/). */
const idSchema = v.pipe(v.string(), v.uuid())
const sessionRequest = v.strictObject({ sessionId: idSchema })
const policies = async () => (await import('~/server/policies/store')).readPolicies()
const backend = async () => {
  const [{ detailStore }, { detailJobs }] = await Promise.all([import('~/plugins/image-edit/server/detail/detail-store'), import('~/plugins/image-edit/server/detail/detail-jobs')])
  return { store: detailStore, jobs: detailJobs }
}
const text = (max: number) => v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(max))
const roleSchema = v.picklist(['main', 'reference'])

/** A session as its page shows it: the session (versions, references, setup) and the queue. */
export type DetailSessionView = { session: DetailSession; queue: DetailQueueState }

/** The server side of the Send to Detail capability over the real store (every picture is a copy through the picture registry). */
async function sender() {
  const [{ createImageDetailServer }, { store }, { copyInto }, { activeFileStore }] = await Promise.all([
    import('~/plugins/image-edit/server/detail/detail-capability'), backend(), import('~/server/pictures'), import('~/server/workspaces/session'),
  ])
  return createImageDetailServer({ store, copy: (ref) => copyInto(activeFileStore(), ref) })
}

export const listDetailSessions = createServerFn({ method: 'GET' }).handler(async (): Promise<DetailSessionSummary[]> => {
  const { store } = await backend()
  return store.sessions()
})

export const createDetailSession = createServerFn({ method: 'POST' })
  .validator(async (value: { name: string; description?: string }) => {
    const { validation } = await policies()
    return v.parse(v.strictObject({ name: text(validation.nameChars), description: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(validation.descriptionChars))) }), value)
  })
  .handler(async ({ data }): Promise<{ id: string }> => {
    const { store } = await backend()
    return { id: (await store.createSession(data)).id }
  })

export const renameDetailSession = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; name: string; description?: string }) => {
    const { validation } = await policies()
    return v.parse(v.strictObject({
      sessionId: idSchema, name: text(validation.nameChars), description: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(validation.descriptionChars))),
    }), value)
  })
  .handler(async ({ data }): Promise<DetailSession> => {
    const { store } = await backend()
    const { sessionId, ...patch } = data
    return store.updateSession(sessionId, patch)
  })

export const deleteDetailSession = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    const { store, jobs } = await backend()
    // The agent first (it can queue work), then the queue, so nothing writes into the session once it is gone.
    await agentSessions.forget('image-detail', data.sessionId)
    await jobs.cancel(data.sessionId)
    await store.deleteSession(data.sessionId)
    return { ok: true as const }
  })

/** The session and its queue; versions a restart left queued or running are picked up first. */
export const getDetailSession = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<DetailSessionView> => {
    const { store, jobs } = await backend()
    await jobs.resume(data.sessionId)
    const session = await store.session(data.sessionId)
    if (!session) throw new Error('This session no longer exists.')
    return { session, queue: await jobs.state(data.sessionId) }
  })

export const getDetailQueue = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<DetailQueueState> => {
    const { jobs } = await backend()
    return jobs.state(data.sessionId)
  })

/** Queues `count` versions of a request (from the main picture unless `from` says otherwise); the queue runs them after this returns. */
export const runDetailWork = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; from?: string; request: DetailRequest; count?: number; label?: string }) => {
    const policy = await policies()
    const { createDetailValidation } = await import('~/plugins/image-edit/contracts/validation')
    return v.parse(v.strictObject({
      sessionId: idSchema, from: v.optional(idSchema), request: createDetailValidation(policy).requestSchema,
      count: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(policy.edit.batchMax))), label: v.optional(text(policy.validation.labelChars)),
    }), value)
  })
  .handler(async ({ data }): Promise<{ versionIds: string[] }> => {
    const { jobs } = await backend()
    return jobs.enqueue(data.sessionId, { from: data.from, request: data.request as DetailRequest, count: data.count, label: data.label, by: 'user' })
  })

/** Stops queued and running work: some versions, or the whole session's (also the plugin's cleanup when it is disabled). */
export const cancelDetailWork = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; versionIds?: string[] }) => v.parse(v.strictObject({ sessionId: idSchema, versionIds: v.optional(v.array(idSchema)) }), value))
  .handler(async ({ data }): Promise<{ cancelled: number }> => {
    const { jobs } = await backend()
    return { cancelled: await jobs.cancel(data.sessionId, data.versionIds) }
  })

export const retryDetailVersion = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; versionId: string }) => v.parse(v.strictObject({ sessionId: idSchema, versionId: idSchema }), value))
  .handler(async ({ data }) => {
    const { jobs } = await backend()
    await jobs.retry(data.sessionId, data.versionId)
    return { ok: true as const }
  })

export const makeDetailMain = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; versionId: string }) => v.parse(v.strictObject({ sessionId: idSchema, versionId: idSchema }), value))
  .handler(async ({ data }): Promise<DetailSession> => {
    const { store } = await backend()
    return store.makeMain(data.sessionId, data.versionId)
  })

/** The main picture goes back to its parent. */
export const undoDetailMain = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<DetailSession> => {
    const { store } = await backend()
    return store.undoMain(data.sessionId)
  })

/** Throws versions out (never the original); queued and running ones stop first. */
export const discardDetailVersions = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; versionIds: string[] }) =>
    v.parse(v.strictObject({ sessionId: idSchema, versionIds: v.pipe(v.array(idSchema), v.minLength(1), v.maxLength((await policies()).edit.versionsMax)) }), value))
  .handler(async ({ data }): Promise<DetailSession> => {
    const { store, jobs } = await backend()
    await jobs.cancel(data.sessionId, data.versionIds)
    return store.discard(data.sessionId, data.versionIds)
  })

/** Reset: the session's work stops and every version goes, the main picture included; the references stay. */
export const resetDetailSession = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(v.strictObject({ sessionId: idSchema }), value))
  .handler(async ({ data }): Promise<DetailSession> => {
    const { store, jobs } = await backend()
    await jobs.cancel(data.sessionId)
    return store.reset(data.sessionId)
  })

/** A version's picture becomes a reference of its own. */
export const addDetailReferenceFromVersion = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; versionId: string; name: string }) => v.parse(v.strictObject({ sessionId: idSchema, versionId: idSchema, name: text(64) }), value))
  .handler(async ({ data }): Promise<DetailSession> => {
    const { store } = await backend()
    return store.addReferenceFromVersion(data.sessionId, data.versionId, data.name)
  })

/**
 * Pictures from any source (dragged or picked from imports, a gallery, a board) into the session, each a copy that keeps what
 * it knew: with role "main" the first becomes the main picture and the others references; with "reference" all are references,
 * named from their labels.
 */
export const addDetailPictures = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; pictures: PictureRef[]; role: 'main' | 'reference' }) => {
    const { edit } = await policies()
    return v.parse(v.strictObject({
      sessionId: idSchema, role: roleSchema,
      pictures: v.pipe(v.array(v.strictObject({ source: v.pipe(v.string(), v.minLength(1), v.maxLength(64)), ref: v.pipe(v.string(), v.minLength(1), v.maxLength(1024)) })), v.minLength(1), v.maxLength(edit.batchMax)),
    }), value)
  })
  .handler(async ({ data }): Promise<DetailSession> => {
    const [{ copyInto }, { activeFileStore }, { store }] = await Promise.all([import('~/server/pictures'), import('~/server/workspaces/session'), backend()])
    if (!await store.session(data.sessionId)) throw new Error('This session no longer exists.')
    // read every picture first, so a missing one refuses the whole add
    const copies = []
    for (const ref of data.pictures) {
      const copy = await copyInto(activeFileStore(), ref)
      if (!copy) throw new Error('That picture is not finished or no longer exists.')
      copies.push({ ref, copy })
    }
    for (const [index, { ref, copy }] of copies.entries()) {
      const label = copy.stored.lineage.at(-1)?.label.trim() || 'Picture'
      await store.importImage(data.sessionId, {
        png: copy.png, name: label, origin: { by: 'picture', source: ref.source, ref: ref.ref, label }, role: index === 0 && data.role === 'main' ? 'main' : 'reference', picture: copy.stored,
      })
    }
    return (await store.session(data.sessionId))!
  })

export const renameDetailReference = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; referenceId: string; name: string }) => v.parse(v.strictObject({ sessionId: idSchema, referenceId: idSchema, name: text(64) }), value))
  .handler(async ({ data }): Promise<DetailSession> => {
    const { store } = await backend()
    return store.renameReference(data.sessionId, data.referenceId, data.name)
  })

export const setDetailReferenceNote = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; referenceId: string; note: string }) =>
    v.parse(v.strictObject({ sessionId: idSchema, referenceId: idSchema, note: v.pipe(v.string(), v.maxLength((await policies()).validation.descriptionChars)) }), value))
  .handler(async ({ data }): Promise<DetailSession> => {
    const { store } = await backend()
    return store.setReferenceNote(data.sessionId, data.referenceId, data.note)
  })

export const removeDetailReference = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; referenceId: string }) => v.parse(v.strictObject({ sessionId: idSchema, referenceId: idSchema }), value))
  .handler(async ({ data }): Promise<DetailSession> => {
    const { store } = await backend()
    return store.removeReference(data.sessionId, data.referenceId)
  })

/** The session's own model and LoRA tree. */
export const setDetailSetup = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; setup: DetailSession['setup'] }) => {
    const { createEditValidation } = await import('~/plugins/image-edit/contracts/validation')
    return v.parse(v.strictObject({ sessionId: idSchema, setup: createEditValidation(await policies()).setupSchema }), value)
  })
  .handler(async ({ data }): Promise<DetailSession> => {
    const { store } = await backend()
    return store.updateSession(data.sessionId, { setup: data.setup })
  })

/** Send to Detail: pictures into a new (named) session or an existing one; answers the session to open. */
export const sendPicturesToDetail = createServerFn({ method: 'POST' })
  .validator(async (value: { pictures: DetailPicture[]; target: DetailTarget }) => {
    const { edit, validation } = await policies()
    return v.parse(v.strictObject({
      pictures: v.pipe(v.array(v.strictObject({
        kind: v.literal('picture'),
        ref: v.strictObject({ source: v.pipe(v.string(), v.minLength(1), v.maxLength(64)), ref: v.pipe(v.string(), v.minLength(1), v.maxLength(1024)) }),
        label: v.pipe(v.string(), v.maxLength(200)),
      })), v.minLength(1), v.maxLength(edit.batchMax)),
      target: v.strictObject({
        session: v.union([v.strictObject({ new: text(validation.nameChars) }), v.strictObject({ id: idSchema })]),
        firstAs: roleSchema,
      }),
    }), value)
  })
  .handler(async ({ data }): Promise<{ sessionId: string }> => (await sender()).send(data.pictures, data.target as DetailTarget))

/** The sessions the Send to Detail popup offers. */
export const listDetailSessionChoices = createServerFn({ method: 'GET' }).handler(async (): Promise<{ id: string; name: string; updatedAt: number }[]> => {
  return (await sender()).sessions()
})

// ---- Queries ----------------------------------------------------------------------------

/** A version's picture as this tab fetches it (the tab session rides along, as on every image route); `thumb` for a thumbnail. */
export function detailVersionUrl(sessionId: string, versionId: string, thumb?: number): string {
  return withTabSession(versionUrl(sessionId, versionId, thumb))
}

/** A reference's picture as this tab fetches it. */
export function detailReferenceUrl(sessionId: string, referenceId: string, thumb?: number): string {
  return withTabSession(referenceUrl(sessionId, referenceId, thumb))
}

export const detailSessionsQuery = queryOptions({ queryKey: ['detail-sessions'], queryFn: () => listDetailSessions(), meta: { reads: [resources.files('workspace', `${DETAIL_SESSIONS}/`)] } })

/**
 * A run event for a version that runs now brings its live progress into the queue; another run's event changes nothing here
 * (a version of this session that starts or ends writes its session.json, whose file event refetches). Every other event is
 * not patched (undefined), so the query refetches.
 */
const patchQueue = (queue: DetailQueueState, job: ImageJob): DetailQueueState =>
  ({ ...queue, running: queue.running.map((item) => item.versionId === job.ownerId ? { ...item, job } : item) })
const runs = (queue: DetailQueueState, job: ImageJob) => queue.running.some((item) => item.versionId === job.ownerId)

const applyRun = applying<DetailSessionView | undefined>((data, event) => {
  if (event.topic !== 'image.run' || !data) return undefined
  return runs(data.queue, event.payload) ? { ...data, queue: patchQueue(data.queue, event.payload) } : data
})
const applyQueueRun = applying<DetailQueueState | undefined>((data, event) => {
  if (event.topic !== 'image.run' || !data) return undefined
  return runs(data, event.payload) ? patchQueue(data, event.payload) : data
})

/** The session page's data: the session and the queue with each running version's live run. */
export function detailSessionQuery(sessionId: string) {
  return queryOptions({
    queryKey: ['detail-session', sessionId],
    queryFn: () => getDetailSession({ data: { sessionId } }),
    meta: { reads: [resources.files('workspace', detailFolder(sessionId)), resources.run('')], apply: applyRun },
  })
}

/** Only the queue (what waits, what runs with its live run, what failed): for a strip that does not need the session. */
export function detailQueueQuery(sessionId: string) {
  return queryOptions({
    queryKey: ['detail-queue', sessionId],
    queryFn: () => getDetailQueue({ data: { sessionId } }),
    meta: { reads: [resources.files('workspace', detailFolder(sessionId)), resources.run('')], apply: applyQueueRun },
  })
}

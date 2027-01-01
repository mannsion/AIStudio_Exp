import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { applying } from '~/lib/query-scope'
import type { AppPolicies } from '~/lib/policies/schema'
import type { ImageJob } from '~/lib/image-runs/types'
import type { PictureRef } from '~/lib/pictures/types'
import { boardFolder, EDIT_BOARDS, stackFolder, versionImageUrl } from '~/plugins/image-edit/contracts/storage'
import { withTabSession } from '~/lib/session/tab-session'
import type {
  EditBoard, EditBoardSummary, EditQueueState, EditRequest, EditStack, EditStackSummary, EditThen,
} from '~/plugins/image-edit/contracts/types'

/** Server functions and queries for Image Edit (src/plugins/image-edit/server/). */
const idSchema = v.pipe(v.string(), v.uuid())
const boardRequest = v.strictObject({ boardId: idSchema })
const stackRequest = v.strictObject({ boardId: idSchema, stackId: idSchema })
const versionRequest = v.strictObject({ boardId: idSchema, stackId: idSchema, versionId: idSchema })
const policies = async () => (await import('~/server/policies/store')).readPolicies()
const backend = async () => {
  const [{ editStore }, { editJobs }] = await Promise.all([import('~/plugins/image-edit/server/edit-store'), import('~/plugins/image-edit/server/edit-jobs')])
  return { store: editStore, jobs: editJobs }
}

const thenSchema = v.picklist(['none', 'pick', 'original', 'replace'])
const text = (max: number) => v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(max))
const seedSchema = v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER))))

/** What a queued version runs (EditRequest), checked against the policy's bounds. */
const requestSchema = (policy: AppPolicies) => {
  const size = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(32))
  const instruction = text(policy.validation.instructionChars)
  const reference = v.nullable(v.strictObject({ stackId: idSchema, versionId: idSchema }))
  const fit = v.picklist(['contain', 'crop', 'stretch'])
  return v.variant('operation', [
    v.strictObject({ operation: v.literal('edit'), instruction, size: v.optional(size), fit: v.optional(v.picklist(['extend', 'crop', 'reframe'])), reference: v.optional(reference), seed: seedSchema }),
    v.strictObject({ operation: v.literal('fill'), instruction, size, seed: seedSchema }),
    v.strictObject({ operation: v.literal('resize'), size, fit }),
    v.strictObject({
      operation: v.literal('enhance'), size, fit, strength: v.pipe(v.number(), v.minValue(0), v.maxValue(1)),
      prompt: v.optional(text(policy.validation.instructionChars)), upscaler: v.optional(v.picklist(['photo', 'art', 'kandinsky'])), seed: seedSchema,
    }),
  ])
}

export type EditWorkInput = { stackId: string; from?: string; request: EditRequest; then?: EditThen; label?: string }

/** A board as its page shows it: the board, every stack (newest first) and the queue. */
export type EditBoardView = { board: EditBoard; stacks: EditStackSummary[]; queue: EditQueueState }

export const listEditBoards = createServerFn({ method: 'GET' }).handler(async (): Promise<EditBoardSummary[]> => {
  const { store } = await backend()
  return store.boards()
})

export const createEditBoard = createServerFn({ method: 'POST' })
  .validator(async (value: { name: string; description?: string }) => {
    const { validation } = await policies()
    return v.parse(v.strictObject({ name: text(validation.nameChars), description: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(validation.descriptionChars))) }), value)
  })
  .handler(async ({ data }): Promise<EditBoard> => {
    const { store } = await backend()
    return store.createBoard(data)
  })

export const updateEditBoard = createServerFn({ method: 'POST' })
  .validator(async (value: { boardId: string; name?: string; description?: string }) => {
    const { validation } = await policies()
    return v.parse(v.strictObject({
      boardId: idSchema, name: v.optional(text(validation.nameChars)), description: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(validation.descriptionChars))),
    }), value)
  })
  .handler(async ({ data }): Promise<EditBoard> => {
    const { store } = await backend()
    const { boardId, ...patch } = data
    return store.updateBoard(boardId, patch)
  })

export const deleteEditBoard = createServerFn({ method: 'POST' })
  .validator((value: { boardId: string }) => v.parse(boardRequest, value))
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    const { store, jobs } = await backend()
    // The agent first (it can queue work), then the queue, so nothing writes into the board once it is gone.
    await agentSessions.forget('image-edit', data.boardId)
    await jobs.cancel(data.boardId)
    await store.deleteBoard(data.boardId)
    return { ok: true as const }
  })

/** The board, its stacks and its queue; versions a restart left queued or running are picked up first. */
export const getEditBoard = createServerFn({ method: 'POST' })
  .validator((value: { boardId: string }) => v.parse(boardRequest, value))
  .handler(async ({ data }): Promise<EditBoardView> => {
    const { store, jobs } = await backend()
    await jobs.resume(data.boardId)
    const board = await store.board(data.boardId)
    if (!board) throw new Error('This board no longer exists.')
    const [stacks, queue] = await Promise.all([store.stacks(data.boardId), jobs.state(data.boardId)])
    return { board, stacks, queue }
  })

export const getEditStack = createServerFn({ method: 'POST' })
  .validator((value: { boardId: string; stackId: string }) => v.parse(stackRequest, value))
  .handler(async ({ data }): Promise<EditStack | null> => {
    const { store } = await backend()
    return store.stack(data.boardId, data.stackId)
  })

/** Pictures from any source (dragged or picked from imports, a gallery, another board) become stacks of their own, each a copy that keeps what it knew. */
export const addPictures = createServerFn({ method: 'POST' })
  .validator(async (value: { boardId: string; pictures: PictureRef[] }) => {
    const { edit } = await policies()
    return v.parse(v.strictObject({
      boardId: idSchema, pictures: v.pipe(v.array(v.strictObject({ source: v.pipe(v.string(), v.minLength(1), v.maxLength(64)), ref: v.pipe(v.string(), v.minLength(1), v.maxLength(1024)) })), v.minLength(1), v.maxLength(edit.batchMax)),
    }), value)
  })
  .handler(async ({ data }): Promise<EditStackSummary[]> => {
    const [{ copyInto }, { activeFileStore }, { summarize }, { store }] = await Promise.all([
      import('~/server/pictures'), import('~/server/workspaces/session'), import('~/plugins/image-edit/domain/stacks'), backend(),
    ])
    const added: EditStackSummary[] = []
    for (const ref of data.pictures) {
      const copy = await copyInto(activeFileStore(), ref)
      if (!copy) throw new Error('That picture is not finished or no longer exists.')
      const label = copy.stored.lineage.at(-1)?.label.trim() || 'Picture'
      added.push(summarize(await store.importImage(data.boardId, { png: copy.png, thumb: null, name: label, origin: { by: 'picture', source: ref.source, ref: ref.ref, label }, picture: copy.stored })))
    }
    return added
  })

export const renameEditStack = createServerFn({ method: 'POST' })
  .validator(async (value: { boardId: string; stackId: string; name: string }) =>
    v.parse(v.strictObject({ ...stackRequest.entries, name: text((await policies()).validation.nameChars) }), value))
  .handler(async ({ data }): Promise<EditStack> => {
    const { store } = await backend()
    return store.renameStack(data.boardId, data.stackId, data.name)
  })

/** Removes stacks and their pictures; their queued and running work stops first. */
export const deleteEditStacks = createServerFn({ method: 'POST' })
  .validator(async (value: { boardId: string; stackIds: string[] }) =>
    v.parse(v.strictObject({ boardId: idSchema, stackIds: v.pipe(v.array(idSchema), v.minLength(1), v.maxLength((await policies()).edit.stacksMax)) }), value))
  .handler(async ({ data }): Promise<{ removed: number }> => {
    const { store, jobs } = await backend()
    for (const stackId of data.stackIds) await jobs.cancel(data.boardId, { stackId })
    return { removed: await store.deleteStacks(data.boardId, data.stackIds) }
  })

export const pickEditVersion = createServerFn({ method: 'POST' })
  .validator((value: { boardId: string; stackId: string; versionId: string }) => v.parse(versionRequest, value))
  .handler(async ({ data }): Promise<EditStack> => {
    const { store } = await backend()
    return store.pick(data.boardId, data.stackId, data.versionId)
  })

/** The version becomes the original (and the pick); `replace` also deletes the old original. */
export const makeEditOriginal = createServerFn({ method: 'POST' })
  .validator((value: { boardId: string; stackId: string; versionId: string; replace: boolean }) => v.parse(v.strictObject({ ...versionRequest.entries, replace: v.boolean() }), value))
  .handler(async ({ data }): Promise<EditStack> => {
    const { store } = await backend()
    return store.makeOriginal(data.boardId, data.stackId, data.versionId, data.replace)
  })

/** Throws versions out (never the original); queued and running ones stop first. */
export const discardEditVersions = createServerFn({ method: 'POST' })
  .validator(async (value: { boardId: string; stackId: string; versionIds: string[] }) =>
    v.parse(v.strictObject({ ...stackRequest.entries, versionIds: v.pipe(v.array(idSchema), v.minLength(1), v.maxLength((await policies()).edit.versionsMax)) }), value))
  .handler(async ({ data }): Promise<EditStack> => {
    const { store, jobs } = await backend()
    for (const versionId of data.versionIds) await jobs.cancel(data.boardId, { stackId: data.stackId, versionId })
    return store.discard(data.boardId, data.stackId, data.versionIds)
  })

/** A version's picture as a new stack of its own (the version stays where it was). */
export const splitEditVersion = createServerFn({ method: 'POST' })
  .validator((value: { boardId: string; stackId: string; versionId: string }) => v.parse(versionRequest, value))
  .handler(async ({ data }): Promise<EditStack> => {
    const { store } = await backend()
    return store.split(data.boardId, data.stackId, data.versionId)
  })

/** Queues work on stacks (each item makes one version, from the stack's pick unless `from` says otherwise); the queue runs it after this returns. */
export const runEditWork = createServerFn({ method: 'POST' })
  .validator(async (value: { boardId: string; work: EditWorkInput[] }) => {
    const policy = await policies()
    return v.parse(v.strictObject({
      boardId: idSchema,
      work: v.pipe(v.array(v.strictObject({
        stackId: idSchema, from: v.optional(idSchema), request: requestSchema(policy), then: v.optional(thenSchema), label: v.optional(text(policy.validation.labelChars)),
      })), v.minLength(1), v.maxLength(policy.edit.batchMax)),
    }), value)
  })
  .handler(async ({ data }): Promise<{ stackId: string; versionId: string }[]> => {
    const [{ uuidv7 }, { store, jobs }] = await Promise.all([import('~/lib/ids'), backend()])
    const batch = uuidv7()
    const picks = new Map<string, string>()
    const work = []
    for (const item of data.work) {
      let from = item.from
      if (!from) {
        if (!picks.has(item.stackId)) {
          const stack = await store.stack(data.boardId, item.stackId)
          if (!stack) throw new Error('That picture no longer exists.')
          picks.set(item.stackId, stack.pick)
        }
        from = picks.get(item.stackId)!
      }
      work.push({ stackId: item.stackId, from, request: item.request as EditRequest, then: item.then, label: item.label, batch, by: 'user' as const })
    }
    return jobs.enqueue(data.boardId, work)
  })

export const retryEditVersion = createServerFn({ method: 'POST' })
  .validator((value: { boardId: string; stackId: string; versionId: string }) => v.parse(versionRequest, value))
  .handler(async ({ data }) => {
    const { jobs } = await backend()
    await jobs.retry(data.boardId, data.stackId, data.versionId)
    return { ok: true as const }
  })

/** Stops queued and running work: one version, one stack's, or the whole board's (also the plugin's cleanup when it is disabled). */
export const cancelEditWork = createServerFn({ method: 'POST' })
  .validator((value: { boardId: string; stackId?: string; versionId?: string }) =>
    v.parse(v.pipe(v.strictObject({ boardId: idSchema, stackId: v.optional(idSchema), versionId: v.optional(idSchema) }), v.check((item) => !item.versionId || Boolean(item.stackId), 'A version needs its stack.')), value))
  .handler(async ({ data }): Promise<{ cancelled: number }> => {
    const { jobs } = await backend()
    return { cancelled: await jobs.cancel(data.boardId, data.stackId ? { stackId: data.stackId, versionId: data.versionId } : undefined) }
  })

export const getEditQueue = createServerFn({ method: 'POST' })
  .validator((value: { boardId: string }) => v.parse(boardRequest, value))
  .handler(async ({ data }): Promise<EditQueueState> => {
    const { jobs } = await backend()
    return jobs.state(data.boardId)
  })

// ---- Queries ----------------------------------------------------------------------------

/** A version's picture as this tab fetches it (the tab session rides along, as on every image route); `thumb` for a thumbnail. */
export function editImageUrl(boardId: string, stackId: string, versionId: string, thumb?: number): string {
  return withTabSession(versionImageUrl(boardId, stackId, versionId, thumb))
}

export const editBoardsQuery = queryOptions({ queryKey: ['edit-boards'], queryFn: () => listEditBoards(), meta: { reads: [resources.files('workspace', `${EDIT_BOARDS}/`)] } })

/**
 * A run event for a version that runs now brings its live progress into the board's queue; another run's event changes
 * nothing here (a version of this board that starts or ends writes its stack, whose file event refetches). Every other
 * event is not patched (undefined), so the board refetches.
 */
const applyRun = applying<EditBoardView | undefined>((data, event) => {
  if (event.topic !== 'image.run' || !data) return undefined
  const job: ImageJob = event.payload
  if (!data.queue.running.some((item) => item.versionId === job.ownerId)) return data
  return { ...data, queue: { ...data.queue, running: data.queue.running.map((item) => item.versionId === job.ownerId ? { ...item, job } : item) } }
})

/** The board page's data: the board, its stacks and the queue with each running version's live run. */
export function editBoardQuery(boardId: string) {
  return queryOptions({
    queryKey: ['edit-board', boardId],
    queryFn: () => getEditBoard({ data: { boardId } }),
    meta: { reads: [resources.files('workspace', boardFolder(boardId)), resources.run('')], apply: applyRun },
  })
}

/** One stack with all of its versions (the stack panel). */
export function editStackQuery(boardId: string, stackId: string) {
  return queryOptions({
    queryKey: ['edit-stack', boardId, stackId],
    queryFn: () => getEditStack({ data: { boardId, stackId } }),
    meta: { reads: [resources.files('workspace', stackFolder(boardId, stackId))] },
  })
}

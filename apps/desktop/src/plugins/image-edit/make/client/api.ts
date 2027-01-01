import { resources } from '~/lib/events/resources'
import { SCRATCH_IMAGES, SCRATCH_LIBRARY, sessionFolder } from '~/plugins/image-edit/make/contracts/storage'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import { withTabSession } from '~/lib/session/tab-session'
import * as v from 'valibot'
import type { ImageJob } from '~/lib/image-runs/types'
import type {
  ImageFolder, ImageLibrary, ImageSession, ImageSessionSummary, ImageSessionUpdate, LearnFeedback, ResolvedScopeConfig, ScopeKey, ScopeView,
  ScratchImageLocation, ScratchImageMetadata, ScratchImagePage, SessionKnowledge, SessionOverrides, SessionRule,
} from '~/plugins/image-edit/make/contracts/types'
import { createImageValidation, imageIdSchema, parseImageSessionUpdate } from '~/plugins/image-edit/make/contracts/validation'
import type { AppPolicies } from '~/lib/policies/schema'
import type { PictureRef } from '~/lib/pictures/types'

/** Server functions and queries for Image › Make (src/server/images/). */
const sessionRequest = v.strictObject({ sessionId: imageIdSchema })
const imageRequest = v.strictObject({ sessionId: imageIdSchema, imageId: imageIdSchema })
const policies = async () => (await import('~/server/policies/store')).readPolicies()
const pageRequest = (policy: AppPolicies) => v.strictObject({
  sessionId: v.nullable(imageIdSchema),
  cursor: v.optional(v.nullable(imageIdSchema)),
  offset: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER))),
  limit: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(policy.images.pageMax))),
  query: v.optional(v.pipe(v.string(), v.maxLength(policy.validation.queryChars))),
  asOf: v.optional(v.nullable(imageIdSchema)),
  engines: v.optional(v.array(createImageValidation(policy).engineIdSchema)),
})

export const listImageSessions = createServerFn({ method: 'GET' }).handler(async (): Promise<ImageSessionSummary[]> => {
  const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
  return imageSessionStore.list()
})

export const getImageSession = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<ImageSession | null> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.get(data.sessionId)
  })

/** A new session on an engine (none: it follows its folder's and the workspace's default), in a folder or at the root. */
export const createImageSession = createServerFn({ method: 'POST' })
  .validator(async (value: { name: string; engine?: string | null; folder?: string | null; concept?: string }) => {
    const validation = createImageValidation(await policies())
    return v.parse(v.strictObject({
      name: validation.sessionNameSchema, engine: v.optional(v.nullable(validation.engineIdSchema)), folder: v.optional(v.nullable(imageIdSchema)), concept: v.optional(validation.conceptSchema),
    }), value)
  })
  .handler(async ({ data }): Promise<ImageSession> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.create({ name: data.name, engine: data.engine ?? undefined, folder: data.folder ?? null, concept: data.concept })
  })

/** Moves a session to a folder, or to the root (null). */
export const moveImageSession = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; folder: string | null }) => v.parse(v.strictObject({ sessionId: imageIdSchema, folder: v.nullable(imageIdSchema) }), value))
  .handler(async ({ data }): Promise<ImageSession> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.moveSession(data.sessionId, data.folder)
  })

/**
 * Moves a session, or a folder with everything in it, into a folder or to the root: dragged in the workspace tree. Setups stay
 * as they are; a session its agent or an image run is working on stops the move.
 */
export const moveImageItem = createServerFn({ method: 'POST' })
  .validator((value: { item: { kind: 'session' | 'folder'; id: string }; folder: string | null }) =>
    v.parse(v.strictObject({ item: v.strictObject({ kind: v.picklist(['session', 'folder']), id: imageIdSchema }), folder: v.nullable(imageIdSchema) }), value))
  .handler(async ({ data }): Promise<{ sessions: number; folders: number }> => {
    const [{ imageSessionStore }, { agentSessions }, { scratchJobs }] = await Promise.all([
      import('~/plugins/image-edit/make/server/session-store'), import('~/server/agents/sessions'), import('~/plugins/image-edit/make/server/session-jobs'),
    ])
    return imageSessionStore.move(data.item, { folder: data.folder }, (sessions) => {
      const working = sessions.find((session) => agentSessions.busy('image-scratchpad', session.id) || scratchJobs.running(session.id))
      return working ? `"${working.name}" is working right now (its agent or an image run). Stop it, then move it.` : null
    })
  })

/** The workspace's folders. */
export const getImageLibrary = createServerFn({ method: 'GET' }).handler(async (): Promise<ImageLibrary> => {
  const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
  return imageSessionStore.library()
})

export const createImageFolder = createServerFn({ method: 'POST' })
  .validator(async (value: { name: string; parent: string | null; description?: string }) => {
    const validation = createImageValidation(await policies())
    return v.parse(v.strictObject({
      name: validation.folderNameSchema, parent: v.nullable(imageIdSchema), description: v.optional(validation.conceptSchema),
    }), value)
  })
  .handler(async ({ data }): Promise<ImageFolder> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.createFolder({ name: data.name, parent: data.parent, description: data.description })
  })

export const updateImageFolder = createServerFn({ method: 'POST' })
  .validator(async (value: { folderId: string; name?: string; description?: string; parent?: string | null }) => {
    const validation = createImageValidation(await policies())
    return v.parse(v.strictObject({
      folderId: imageIdSchema, name: v.optional(validation.folderNameSchema), description: v.optional(validation.conceptSchema), parent: v.optional(v.nullable(imageIdSchema)),
    }), value)
  })
  .handler(async ({ data }): Promise<ImageFolder> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.updateFolder(data.folderId, { name: data.name, description: data.description, parent: data.parent })
  })

/** Deletes a folder: its sessions and subfolders move up to its parent. */
export const deleteImageFolder = createServerFn({ method: 'POST' })
  .validator((value: { folderId: string }) => v.parse(v.strictObject({ folderId: imageIdSchema }), value))
  .handler(async ({ data }): Promise<{ movedSessions: number; movedFolders: number }> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.removeFolder(data.folderId)
  })

/** A scope's setup and rules: its own, what it inherits and what applies. */
export const getScopeView = createServerFn({ method: 'POST' })
  .validator(async (value: { scope: ScopeKey; engine?: string }) => {
    const validation = createImageValidation(await policies())
    return v.parse(v.strictObject({ scope: validation.scopeKeySchema, engine: v.optional(validation.engineIdSchema) }), value)
  })
  .handler(async ({ data }): Promise<ScopeView> => {
    const [{ imageSessionStore }, { scopeView }] = await Promise.all([
      import('~/plugins/image-edit/make/server/session-store'), import('~/plugins/image-edit/make/server/session-setup'),
    ])
    return scopeView(imageSessionStore, data.scope, data.engine ? { engine: data.engine } : undefined)
  })

/** /config for a folder or session: keeps what differs from what the scope inherits (on the draft's engine), then reads the view again. */
export const saveScopeConfig = createServerFn({ method: 'POST' })
  .validator(async (value: { scope: ScopeKey; draft: ResolvedScopeConfig }) => {
    const validation = createImageValidation(await policies())
    return v.parse(v.strictObject({ scope: validation.scopeKeySchema, draft: validation.resolvedScopeConfigSchema }), value)
  })
  .handler(async ({ data }): Promise<ScopeView> => {
    const [{ imageSessionStore }, { scopeView }, { ownOverrides }] = await Promise.all([
      import('~/plugins/image-edit/make/server/session-store'), import('~/plugins/image-edit/make/server/session-setup'), import('~/plugins/image-edit/make/domain/scopes'),
    ])
    const draft = data.draft as ResolvedScopeConfig
    const view = await scopeView(imageSessionStore, data.scope, { engine: draft.engine })
    await imageSessionStore.setScopeConfig(data.scope, ownOverrides(draft, view.setup))
    return scopeView(imageSessionStore, data.scope)
  })

/** A scope's own rules and the inherited ones it turns off, then the view read again. */
export const saveScopeRules = createServerFn({ method: 'POST' })
  .validator(async (value: { scope: ScopeKey; rules: SessionRule[]; hidden: string[] }) => {
    const validation = createImageValidation(await policies())
    return v.parse(v.strictObject({ scope: validation.scopeKeySchema, rules: validation.sessionRulesSchema, hidden: validation.ruleIdsSchema }), value)
  })
  .handler(async ({ data }): Promise<ScopeView> => {
    const [{ imageSessionStore }, { scopeView }] = await Promise.all([
      import('~/plugins/image-edit/make/server/session-store'), import('~/plugins/image-edit/make/server/session-setup'),
    ])
    await imageSessionStore.setScopeRules(data.scope, data.rules, data.hidden)
    return scopeView(imageSessionStore, data.scope)
  })

export const updateImageSession = createServerFn({ method: 'POST' })
  .validator((value: ImageSessionUpdate) => parseImageSessionUpdate(value, null))
  .handler(async ({ data }): Promise<ImageSession> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.update(data)
  })

export const deleteImageSession = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    const { scratchJobs } = await import('~/plugins/image-edit/make/server/session-jobs')
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    // The agent first (it can start runs), then any run, so nothing writes into the session once it is gone.
    await agentSessions.forget('image-scratchpad', data.sessionId)
    await scratchJobs.cancel(data.sessionId)
    await imageSessionStore.remove(data.sessionId)
    return { ok: true as const }
  })

/** /memory: replace the session's knowledge wholesale (card edits and the Raw JSON tab both save the whole set). */
export const saveSessionKnowledge = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; knowledge: SessionKnowledge }) =>
    v.parse(v.strictObject({ sessionId: imageIdSchema, knowledge: (await policies().then(createImageValidation)).sessionKnowledgeSchema }), value))
  .handler(async ({ data }): Promise<ImageSession> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.updateKnowledge(data.sessionId, () => data.knowledge)
  })

/** /memory: undo to the knowledge set kept before the most recent change. */
export const undoSessionKnowledge = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<ImageSession> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    const { undoKnowledge } = await import('~/plugins/image-edit/make/server/agent/knowledge')
    return imageSessionStore.updateKnowledge(data.sessionId, undoKnowledge)
  })

/** /memory clear: forget everything the agent learned this session. */
export const clearSessionKnowledge = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<ImageSession> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.updateKnowledge(data.sessionId, (current) => ({ entries: [], revision: current.revision + 1, alignedAt: null, previous: current.entries.length ? current.entries : current.previous }))
  })

/** /rule add, /rules (reorder, edit, delete), /rules clear: replace the session's rule list wholesale, highest priority first. */
export const saveSessionRules = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; rules: SessionRule[] }) =>
    v.parse(v.strictObject({ sessionId: imageIdSchema, rules: (await policies().then(createImageValidation)).sessionRulesSchema }), value))
  .handler(async ({ data }): Promise<ImageSession> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.setRules(data.sessionId, data.rules)
  })

/** /sysprompt, /tools: this session's override of the rendered agent; an empty object (no keys) resets to shipped. */
export const saveSessionOverrides = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; overrides: SessionOverrides }) =>
    v.parse(v.strictObject({ sessionId: imageIdSchema, overrides: (await policies().then(createImageValidation)).sessionOverridesSchema }), value))
  .handler(async ({ data }): Promise<ImageSession> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.setOverrides(data.sessionId, data.overrides)
  })

/** The feedback card for a waiting manual learn attempt: scores it and lets the task continue. */
export const submitLearnFeedback = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; imageId: string; feedback: LearnFeedback }) =>
    v.parse(v.strictObject({ ...imageRequest.entries, feedback: (await policies().then(createImageValidation)).learnFeedbackSchema }), value))
  .handler(async ({ data }): Promise<{ ok: true }> => {
    const { submitFeedback } = await import('~/plugins/image-edit/make/server/agent/tasks')
    await submitFeedback(data.sessionId, data.imageId, data.feedback)
    return { ok: true }
  })

/**
 * A page of finished images, newest first: one session, or every session when sessionId is null. After `cursor`, else
 * from `offset`; `asOf` (an image id) leaves out the images newer than it (session-store `listing`).
 */
export const listScratchImages = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string | null; cursor?: string | null; offset?: number; limit?: number; query?: string; asOf?: string | null; engines?: string[] }) => v.parse(pageRequest(await policies()), value))
  .handler(async ({ data }): Promise<ScratchImagePage> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.images(data.sessionId, data)
  })

/** Every image id of a gallery's list (the same `query` and `asOf`), newest first: its select-all. */
export const listScratchImageIds = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string | null; query?: string; asOf?: string | null; engines?: string[] }) => {
    const policy = await policies()
    return v.parse(v.strictObject({
      sessionId: v.nullable(imageIdSchema),
      query: v.optional(v.pipe(v.string(), v.maxLength(policy.validation.queryChars))), asOf: v.optional(v.nullable(imageIdSchema)), engines: v.optional(v.array(createImageValidation(policy).engineIdSchema)),
    }), value)
  })
  .handler(async ({ data }): Promise<string[]> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.imageIds(data.sessionId, data)
  })

/** Where an image sits in a gallery's list (the same `query` and `asOf`), with its neighbours. */
export const locateScratchImage = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string | null; imageId: string; query?: string; asOf?: string | null; engines?: string[] }) => {
    const policy = await policies()
    return v.parse(v.strictObject({
      sessionId: v.nullable(imageIdSchema), imageId: imageIdSchema,
      query: v.optional(v.pipe(v.string(), v.maxLength(policy.validation.queryChars))), asOf: v.optional(v.nullable(imageIdSchema)), engines: v.optional(v.array(createImageValidation(policy).engineIdSchema)),
    }), value)
  })
  .handler(async ({ data }): Promise<ScratchImageLocation> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.locate(data.sessionId, data.imageId, data)
  })

/** The engines a session's images were made on, with their counts, most images first (the gallery's engine filter). */
export const listSessionEngines = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<{ engine: string; count: number }[]> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.engines(data.sessionId)
  })

export const getScratchImageMetadata = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; imageId: string }) => v.parse(imageRequest, value))
  .handler(async ({ data }): Promise<ScratchImageMetadata | null> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.metadata(data.sessionId, data.imageId)
  })

/**
 * Copies pictures (a drag from anywhere, "Add from imports") into a session's gallery as finished images: each keeps what
 * it knew about itself (origin, lineage with one more step, vision and judge, never run again). The session's current image
 * does not change. `missing` counts the pictures that are gone.
 */
export const copyPicturesIntoSession = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; pictures: PictureRef[] }) => {
    const { images } = await policies()
    const text = v.pipe(v.string(), v.minLength(1), v.maxLength(512))
    return v.parse(v.strictObject({
      sessionId: imageIdSchema,
      pictures: v.pipe(v.array(v.strictObject({ source: text, ref: text })), v.minLength(1), v.maxLength(images.pageMax)),
    }), value)
  })
  .handler(async ({ data }): Promise<{ added: { imageId: string; label: string }[]; missing: number }> => {
    const [{ imageSessionStore }, { copyInto }, { activeFileStore }] = await Promise.all([
      import('~/plugins/image-edit/make/server/session-store'), import('~/server/pictures'), import('~/server/workspaces/session'),
    ])
    const store = activeFileStore()
    const added: { imageId: string; label: string }[] = []
    let missing = 0
    for (const ref of data.pictures) {
      const copied = await copyInto(store, ref)
      if (!copied) { missing += 1; continue }
      // the copy's last lineage step names the picture it came from: its label is the new image's
      added.push(await imageSessionStore.addPicture(data.sessionId, { png: copied.png, label: copied.stored.lineage.at(-1)?.label ?? '', picture: copied.stored }))
    }
    return { added, missing }
  })

export const selectScratchImage = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; imageId: string }) => v.parse(imageRequest, value))
  .handler(async ({ data }): Promise<ImageSession> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.select(data.sessionId, data.imageId)
  })

/**
 * Deletes images of a session at once (the gallery's Delete, a tile's ✕, the viewer), at most a page's worth
 * (`images.pageMax`) a call: `refused` names those still being made (their run has to stop first).
 */
export const deleteSessionImages = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; imageIds: string[] }) =>
    v.parse(v.strictObject({ sessionId: imageIdSchema, imageIds: v.pipe(v.array(imageIdSchema), v.minLength(1), v.maxLength((await policies()).images.pageMax)) }), value))
  .handler(async ({ data }): Promise<{ session: ImageSession; refused: string[] }> => {
    const { imageSessionStore } = await import('~/plugins/image-edit/make/server/session-store')
    return imageSessionStore.deleteImages(data.sessionId, data.imageIds)
  })

/** Run an image again: `replay` reuses its seed, `variation` draws a new one. */
export const rerunScratchImage = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; imageId: string; kind: 'replay' | 'variation' }) =>
    v.parse(v.strictObject({ ...imageRequest.entries, kind: v.picklist(['replay', 'variation']) }), value))
  .handler(async ({ data }): Promise<ImageJob> => {
    const { scratchJobs } = await import('~/plugins/image-edit/make/server/session-jobs')
    return (await scratchJobs.start(data)).job
  })

export const getScratchJob = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<ImageJob | null> => {
    const { scratchJobs } = await import('~/plugins/image-edit/make/server/session-jobs')
    return scratchJobs.get(data.sessionId)
  })

export const cancelScratchJob = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<ImageJob | null> => {
    const { scratchJobs } = await import('~/plugins/image-edit/make/server/session-jobs')
    return scratchJobs.cancel(data.sessionId)
  })

/**
 * The size and steps a generation in this session would use right now, resolved as a run resolves them (session-jobs.ts):
 * size is the session's effective size (its own or a folder's), else the model's native size (`source`), null
 * when none is known (the run would fail); steps is the /config Steps, else the model's recipe, else the preset, else the
 * engine workflow's default (`runSteps`). `problem` instead says why its runs are refused (no model of its engine installed,
 * a model of another engine). With a second pass, `output` is the size the pictures come out at (the size is what is drawn); a
 * second pass that would pass the largest image size is a `problem`. Null for a session that is gone.
 */
export const getEffectiveSessionSize = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<{ size: { width: number; height: number; source: 'auto' | 'set' } | null; output?: { width: number; height: number } | null; steps: number | null; problem?: string } | null> => {
    const [{ imageSessionStore }, { sessionInference, sessionSize, defaultSetupDeps }, { agentDocStore }, { readPolicies }, { resolveImageSize, generationSizes, inferenceProblem }, { runSteps }, { outputSize }] = await Promise.all([
      import('~/plugins/image-edit/make/server/session-store'), import('~/plugins/image-edit/make/server/session-setup'),
      import('~/server/agent-docs/store'), import('~/server/policies/store'), import('~/lib/image-inference/config'), import('~/lib/image-inference/plan'), import('~/lib/image-inference/refine'),
    ])
    const session = await imageSessionStore.get(data.sessionId)
    if (!session) return null
    const [inference, policies, own] = await Promise.all([
      sessionInference(imageSessionStore, data.sessionId, await agentDocStore.load(), defaultSetupDeps), readPolicies(), sessionSize(imageSessionStore, data.sessionId),
    ])
    const problem = inferenceProblem(inference)
    if (problem) return { size: null, steps: null, problem: problem.reason }
    const label = inference.model.title ?? inference.model.name ?? inference.definition.label
    const steps = runSteps(inference, { fallbackSteps: session.settings.steps })
    let size: { width: number; height: number; source: 'auto' | 'set' } | null = null
    try {
      size = { ...resolveImageSize(null, own, generationSizes(inference), policies.images.dimensions, label), source: own ? 'set' : 'auto' }
    } catch { size = null }
    if (!size || !inference.refine) return { size, steps }
    try {
      return { size, output: outputSize(size, inference.refine, policies.images.dimensions), steps }
    } catch (error) { return { size, steps, problem: error instanceof Error ? error.message : String(error) } }
  })

// ---- Queries ----------------------------------------------------------------------------

export const imageSessionsQuery = queryOptions({ queryKey: ['image-sessions'], queryFn: () => listImageSessions(), meta: { reads: [resources.files('workspace', `${SCRATCH_IMAGES}/`)] } })

export function imageSessionQuery(sessionId: string) {
  return queryOptions({ queryKey: ['image-session', sessionId], queryFn: () => getImageSession({ data: { sessionId } }), meta: { reads: [resources.files('workspace', `${sessionFolder(sessionId)}session.json`)] } })
}

/** The gallery header's effective size and steps, resolved exactly as a run would (session-jobs.ts). */
export function effectiveSessionSizeQuery(sessionId: string) {
  return queryOptions({
    queryKey: ['image-session', sessionId, 'effective-size'],
    queryFn: () => getEffectiveSessionSize({ data: { sessionId } }),
    meta: { reads: [resources.files('workspace', `${sessionFolder(sessionId)}session.json`), resources.files('workspace', SCRATCH_LIBRARY), ...resources.effectiveSettings('agents/'), resources.weightroomModels] },
  })
}

/** The workspace's folders (the tree, the landing page and the scope pages read it). */
export const imageLibraryQuery = queryOptions({
  queryKey: ['image-library'],
  queryFn: () => getImageLibrary(),
  meta: { reads: [resources.files('workspace', SCRATCH_LIBRARY)] },
})

/** A folder's or session's setup and rules as they apply now. */
export function scopeViewQuery(scope: ScopeKey) {
  return queryOptions({
    queryKey: ['image-scope', scope.kind, scope.id],
    queryFn: () => getScopeView({ data: { scope } }),
    meta: {
      reads: [
        resources.files('workspace', SCRATCH_LIBRARY),
        ...(scope.kind === 'session' ? [resources.files('workspace', `${sessionFolder(scope.id)}session.json`)] : []),
        ...resources.effectiveSettings('agents/'),
      ],
    },
  })
}

/** What a gallery list reads: the session's folder, or every session's. */
const galleryReads = (sessionId: string | null) => [resources.files('workspace', sessionId ? sessionFolder(sessionId) : `${SCRATCH_IMAGES}/`)]

/**
 * One page of a gallery list (`pageIndex` × `pageSize` in); key ['scratch-images', sessionId | 'all', query, …]. A
 * gallery scrolled away from its top asks `asOf` its newest image ('live' otherwise), so new images do not move it.
 */
export function scratchImagePageQuery(sessionId: string | null, query: string, pageSize: number, asOf: string | null, pageIndex: number, engines: string[] = []) {
  return queryOptions({
    queryKey: ['scratch-images', sessionId ?? 'all', query, pageSize, asOf ?? 'live', pageIndex, [...engines].sort().join(',')],
    queryFn: () => listScratchImages({ data: { sessionId, offset: pageIndex * pageSize, limit: pageSize, query, asOf, engines } }),
    meta: { reads: galleryReads(sessionId) },
  })
}

/** Where an image sits in a gallery list, with its neighbours (the viewer's steps; a gallery scrolling to an image). */
export function scratchImageLocationQuery(sessionId: string | null, imageId: string, query: string, asOf: string | null, engines: string[] = []) {
  return queryOptions({
    queryKey: ['scratch-images', sessionId ?? 'all', query, 'locate', asOf ?? 'live', imageId, [...engines].sort().join(',')],
    queryFn: () => locateScratchImage({ data: { sessionId, imageId, query, asOf, engines } }),
    meta: { reads: galleryReads(sessionId) },
  })
}

/** The engines a session's images were made on (the gallery's engine filter). */
export function sessionEnginesQuery(sessionId: string) {
  return queryOptions({
    queryKey: ['scratch-images', sessionId, 'engines'],
    queryFn: () => listSessionEngines({ data: { sessionId } }),
    meta: { reads: galleryReads(sessionId) },
  })
}

export function scratchMetadataQuery(sessionId: string, imageId: string) {
  return queryOptions({
    queryKey: ['scratch-image-metadata', sessionId, imageId],
    meta: { reads: [resources.files('workspace', `${sessionFolder(sessionId)}images/${imageId}/metadata.json`)] },
    queryFn: () => getScratchImageMetadata({ data: { sessionId, imageId } }),
  })
}

/** Served by routes/api/images/$sessionId/$imageId.ts; image files never change once written. */
export function scratchImageUrl(sessionId: string, imageId: string) {
  return withTabSession(`/api/images/${sessionId}/${imageId}`)
}

/** A thumbnail fitting `edge` px (the server rounds it up to one of its thumbnail sizes), from the same route. */
export function scratchThumbnailUrl(sessionId: string, imageId: string, edge: number) {
  return withTabSession(`/api/images/${sessionId}/${imageId}?thumb=${edge}`)
}

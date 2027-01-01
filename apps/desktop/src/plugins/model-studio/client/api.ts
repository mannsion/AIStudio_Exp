import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { resources } from '~/lib/events/resources'
import type { ImageJob } from '~/lib/image-runs/types'
import { applying } from '~/lib/query-scope'
import { withTabSession } from '~/lib/session/tab-session'
import { uuidv7 } from '~/lib/ids'
import { createForgeValidation, forgeIdSchema } from '~/plugins/model-studio/contracts/validation'
import { libraryFile, maskUrl, renderFile, renderImageUrl, sessionFolder, sessionsFolder, traceUrl } from '~/plugins/model-studio/contracts/storage'
import type {
  ComponentRef, Feature, ForgeCreate, ForgeDraft, ForgeDraftForm, ForgeFolder, ForgeHunt, ForgeLibrary, ForgeRender, ForgeRenderSummary, ForgeRenderTag, ForgeSave, ForgeSession, ForgeSessionSummary, RackLora, Signature,
} from '~/plugins/model-studio/contracts/types'
import type { ForgeQueueState } from '~/plugins/model-studio/server/context'

/** Server functions and queries for Model Studio (src/plugins/model-studio/server/). Organized by section; run endpoints are their own section. */
const idSchema = forgeIdSchema
const sessionRequest = v.strictObject({ sessionId: idSchema })
const policies = async () => (await import('~/server/policies/store')).readPolicies()
const validation = async () => createForgeValidation(await policies())
const storeOf = async () => (await import('~/plugins/model-studio/server/session-store')).forgeStore
const jobsOf = async () => (await import('~/plugins/model-studio/server/forge-jobs')).forgeJobs

/** A session as its page shows it: the session, its renders (oldest first) and the work queue. */
export type ForgeSessionView = { session: ForgeSession; renders: ForgeRenderSummary[]; queue: ForgeQueueState }

// ---- Library: the folder tree ----------------------------------------------------------

export const getForgeLibrary = createServerFn({ method: 'GET' }).handler(async (): Promise<ForgeLibrary> => (await storeOf()).library())

export const createForgeFolder = createServerFn({ method: 'POST' })
  .validator(async (value: { name: string; line: string; parent: string | null }) => {
    const { nameSchema, lineIdSchema } = await validation()
    return v.parse(v.strictObject({ name: nameSchema, line: lineIdSchema, parent: v.nullable(idSchema) }), value)
  })
  .handler(async ({ data }): Promise<ForgeFolder> => (await storeOf()).createFolder(data))

export const renameForgeFolder = createServerFn({ method: 'POST' })
  .validator(async (value: { folderId: string; name: string }) => v.parse(v.strictObject({ folderId: idSchema, name: (await validation()).nameSchema }), value))
  .handler(async ({ data }): Promise<ForgeFolder> => (await storeOf()).renameFolder(data.folderId, data.name))

/** Removes the folder only: its sessions and subfolders move up to its parent. */
export const deleteForgeFolder = createServerFn({ method: 'POST' })
  .validator((value: { folderId: string }) => v.parse(v.strictObject({ folderId: idSchema }), value))
  .handler(async ({ data }): Promise<{ movedSessions: number; movedFolders: number }> => (await storeOf()).removeFolder(data.folderId))

/** A session or folder dragged onto a line or a folder. */
export const moveForgeItem = createServerFn({ method: 'POST' })
  .validator(async (value: { item: { kind: 'session' | 'folder'; id: string }; line: string; folder: string | null }) =>
    v.parse(v.strictObject({
      item: v.strictObject({ kind: v.picklist(['session', 'folder']), id: idSchema }), line: (await validation()).lineIdSchema, folder: v.nullable(idSchema),
    }), value))
  .handler(async ({ data }) => {
    const [store, { agentSessions }] = await Promise.all([storeOf(), import('~/server/agents/sessions')])
    return store.move(data.item, { line: data.line, folder: data.folder }, (sessions) => {
      const working = sessions.find((session) => agentSessions.busy('lora-forge', session.id))
      return working ? `"${working.name}" is working right now (its agent). Stop it, then move it.` : null
    })
  })

// ---- Sessions ---------------------------------------------------------------------------

export const listForgeSessions = createServerFn({ method: 'GET' }).handler(async (): Promise<ForgeSessionSummary[]> => (await storeOf()).sessions())

export const createForgeSession = createServerFn({ method: 'POST' })
  .validator(async (value: ForgeCreate) => (await validation()).parseCreate(value))
  .handler(async ({ data }): Promise<ForgeSession> => (await storeOf()).createSession(data))

/** The session, its renders and its queue; renders a restart left queued or running are picked up first. */
export const getForgeSession = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<ForgeSessionView> => {
    const [store, jobs] = await Promise.all([storeOf(), jobsOf()])
    await jobs.resume(data.sessionId)
    const session = await store.session(data.sessionId)
    if (!session) throw new Error('This session no longer exists.')
    const [renders, queue] = await Promise.all([store.renders(data.sessionId), jobs.state(data.sessionId)])
    return { session, renders, queue }
  })

/** What the session page may change by hand: its name, concept, setup, rack, mode and selected render (the agent has its tools for the rest). */
export type ForgeSessionPatch = Partial<Pick<ForgeSession, 'name' | 'concept' | 'rack' | 'mode' | 'selected'>> & { setup?: Partial<ForgeSession['setup']> }

export const updateForgeSession = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; patch: ForgeSessionPatch }) => {
    const forge = await validation()
    return v.parse(v.strictObject({
      sessionId: idSchema,
      patch: v.strictObject({
        name: v.optional(forge.nameSchema), concept: v.optional(forge.conceptSchema), setup: v.optional(forge.setupPatchSchema), rack: v.optional(forge.rackSchema),
        mode: v.optional(v.picklist(['explore', 'dissect', 'trace', 'forge', 'hunt'])), selected: v.optional(v.nullable(idSchema)),
      }),
    }), value)
  })
  .handler(async ({ data }): Promise<ForgeSession> => {
    const { setup, ...rest } = data.patch
    return (await storeOf()).updateSession(data.sessionId, (session) => ({ ...session, ...rest, ...(setup ? { setup: { ...session.setup, ...setup } } : {}) }))
  })

export const deleteForgeSession = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }) => {
    const [{ agentSessions }, store, jobs] = await Promise.all([import('~/server/agents/sessions'), storeOf(), jobsOf()])
    // The agent first (it can queue work), then the queue, so nothing writes into the session once it is gone.
    await agentSessions.forget('lora-forge', data.sessionId)
    await jobs.cancel(data.sessionId)
    await store.deleteSession(data.sessionId)
    return { ok: true as const }
  })

// ---- Renders ----------------------------------------------------------------------------

export const getForgeRender = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; renderId: string }) => v.parse(v.strictObject({ sessionId: idSchema, renderId: idSchema }), value))
  .handler(async ({ data }): Promise<ForgeRender | null> => (await storeOf()).render(data.sessionId, data.renderId))

/** Removes renders with their pictures, masks and traces; their queued and running work stops first. */
export const deleteForgeRenders = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; renderIds: string[] }) =>
    v.parse(v.strictObject({ sessionId: idSchema, renderIds: v.pipe(v.array(idSchema), v.minLength(1), v.maxLength((await policies()).studio.rendersMax)) }), value))
  .handler(async ({ data }): Promise<{ removed: number }> => {
    const [store, jobs] = await Promise.all([storeOf(), jobsOf()])
    for (const renderId of data.renderIds) await jobs.cancel(data.sessionId, { renderId })
    return { removed: await store.deleteRenders(data.sessionId, data.renderIds) }
  })

// ---- Work: the queue ---------------------------------------------------------------------

/** Stops queued and running work: one render, or the whole session's (also the plugin's cleanup when it is disabled). */
export const cancelForgeWork = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; renderId?: string }) => v.parse(v.strictObject({ sessionId: idSchema, renderId: v.optional(idSchema) }), value))
  .handler(async ({ data }): Promise<{ cancelled: number }> => {
    const jobs = await jobsOf()
    return { cancelled: await jobs.cancel(data.sessionId, data.renderId ? { renderId: data.renderId } : undefined) }
  })

// ---- Runs (render, trace, dissect, save: the work the queue runs) -----------------------------

/**
 * Queues renders of the session's concept, setup and rack as they are now: `count` of them, one per seed (seeds given
 * first, the rest drawn), tagged `tag`. Returns their ids; they run after this call returns.
 */
export const runForgeRenders = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; count: number; seeds?: number[]; reuseSeeds?: boolean; tag?: ForgeRenderTag }) =>
    v.parse(v.strictObject({
      sessionId: idSchema,
      count: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue((await policies()).studio.hunt.rendersMax)),
      seeds: v.optional(v.array(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER)))),
      reuseSeeds: v.optional(v.boolean()),
      tag: v.optional(v.picklist(['explore', 'ablation', 'hunt', 'preview', 'manual'])),
    }), value))
  .handler(async ({ data }): Promise<{ renderIds: string[] }> => {
    const [store, jobs, plan] = await Promise.all([storeOf(), jobsOf(), import('~/plugins/model-studio/server/plan')])
    const session = await store.session(data.sessionId)
    if (!session) throw new Error('This session no longer exists.')
    if (!session.concept.prompt.trim()) throw new Error('Write the concept first: it is the prompt every render uses.')
    let given = data.seeds
    if (!given && data.reuseSeeds) {
      // the seeds of the newest renders, so a changed rack or setup is compared on the same seeds
      const recent = (await store.renders(data.sessionId)).slice(-data.count)
      given = (await Promise.all(recent.map((item) => store.render(data.sessionId, item.id)))).flatMap((item) => item ? [item.recipe.seed] : [])
    }
    const inits = plan.renderInits(session, plan.seedsFor(data.count, given), [data.tag ?? 'manual'], uuidv7)
    const queued = await jobs.enqueue(data.sessionId, inits)
    return { renderIds: queued.map((item) => item.renderId) }
  })

/** Traces a finished render: it is re-run with the tracer on and the masks of its segmented features. */
export const traceForgeRender = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; renderId: string }) => v.parse(v.strictObject({ sessionId: idSchema, renderId: idSchema }), value))
  .handler(async ({ data }): Promise<{ ok: true }> => {
    await (await jobsOf()).trace(data.sessionId, data.renderId)
    return { ok: true }
  })

/** Names features on a finished render and queues one SAM 3 run for each; returns the render's features as they are now. */
export const dissectForgeRender = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; renderId: string; features?: string[] }) => {
    const forge = await validation()
    const featuresMax = (await policies()).studio.dissect.featuresMax
    return v.parse(v.strictObject({
      sessionId: idSchema, renderId: idSchema,
      features: v.optional(v.pipe(v.array(forge.nameSchema), v.minLength(1), v.maxLength(featuresMax))),
    }), value)
  })
  .handler(async ({ data }): Promise<Feature[]> => {
    const [store, jobs] = await Promise.all([storeOf(), jobsOf()])
    const render = await store.render(data.sessionId, data.renderId)
    if (!render) throw new Error('This render no longer exists.')
    // names given are segmented by their own words (a known name keeps its phrase); none given runs the render's features again
    const named = data.features
      ? data.features.map((name) => ({ name, phrase: render.features.find((item) => item.name.toLowerCase() === name.toLowerCase())?.phrase ?? name }))
      : render.features.map((item) => ({ name: item.name, phrase: item.phrase }))
    if (!named.length) throw new Error('Name the features to find first (or ask Bit): there is nothing to dissect yet.')
    return jobs.dissect(data.sessionId, data.renderId, named)
  })

/**
 * Save LoRA (the user's, from the save dialog): bakes the draft, registers it in the model library with its lineage and
 * stamps the draft as saved. Waits for it, so the dialog can show the result.
 */
export const saveForgeLora = createServerFn({ method: 'POST' })
  .validator(async (value: ForgeSave) => {
    const forge = await validation()
    return v.parse(v.strictObject({ session: idSchema, draft: idSchema, form: forge.draftFormSchema }), value)
  })
  .handler(async ({ data }): Promise<{ record: string; file: string }> => (await import('~/plugins/model-studio/server/register')).saveForgeLora(data))

/** The session's queue: what waits, what runs (with its live run) and what failed. */
export const forgeQueueState = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<ForgeQueueState> => (await jobsOf()).state(data.sessionId))

/** Runs a failed or cancelled render again (or, for a finished one, its failed trace or mask runs). */
export const retryForgeWork = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; renderId: string }) => v.parse(v.strictObject({ sessionId: idSchema, renderId: idSchema }), value))
  .handler(async ({ data }): Promise<{ ok: true }> => {
    await (await jobsOf()).retry(data.sessionId, data.renderId)
    return { ok: true }
  })

// ---- Runs: ablation, signatures, drafts and hunts -----------------------------------------

const componentRefSchema = v.strictObject({
  sha256: v.pipe(v.string(), v.maxLength(128)),
  block: v.union([v.pipe(v.number(), v.integer(), v.minValue(0)), v.literal('global')]),
  module: v.pipe(v.string(), v.minLength(1), v.maxLength(256)),
  k: v.pipe(v.number(), v.integer(), v.minValue(0)),
})

/**
 * Renders a traced render again on its seed and prompt with only the named components on (`keep`) or with them off
 * (`drop`): a signature's, or components given. Scoring the result is the agent's (its `ablate` tool); this queues the renders.
 */
export const ablateForgeRender = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; renderId: string; mode: 'keep' | 'drop'; signature?: string; components?: ComponentRef[] }) =>
    v.parse(v.strictObject({
      sessionId: idSchema, renderId: idSchema, mode: v.picklist(['keep', 'drop']), signature: v.optional(idSchema),
      components: v.optional(v.pipe(v.array(componentRefSchema), v.minLength(1), v.maxLength(2000))),
    }), value))
  .handler(async ({ data }): Promise<{ renderIds: string[] }> => {
    if (!data.signature === !data.components) throw new Error('Name what to switch: a signature, or components, not both.')
    const [store, jobs, work] = await Promise.all([storeOf(), jobsOf(), import('~/plugins/model-studio/server/agent/work')])
    const [session, render] = await Promise.all([store.session(data.sessionId), store.render(data.sessionId, data.renderId)])
    if (!session) throw new Error('This session no longer exists.')
    if (!render || render.status !== 'complete') throw new Error('Only a finished render can be ablated.')
    if (!render.trace) throw new Error('Trace the render first: components are read from its trace.')
    const header = await store.readTraceHeader(data.sessionId, data.renderId)
    if (!header) throw new Error('This render\'s trace header is gone: trace it again.')
    const signature = data.signature ? session.signatures.find((item) => item.id === data.signature) : null
    if (data.signature && !signature) throw new Error('That signature no longer exists.')
    const picked: ComponentRef[] = signature ? signature.components.map((item) => item.ref) : data.components!
    const rack = data.mode === 'keep' ? work.keepOnlyRack(render.recipe.rack, picked, header) : work.dropRack(render.recipe.rack, picked, header)
    const recipe = { ...render.recipe, rack }
    const label = `${data.mode === 'keep' ? 'Only' : 'Without'} ${signature?.name ?? `${picked.length} components`} · seed ${recipe.seed}`
    const queued = await jobs.enqueue(data.sessionId, [{ id: uuidv7(), recipe, label, tags: ['ablation'] }])
    return { renderIds: queued.map((item) => item.renderId) }
  })

/** A signature from components picked on a traced render's feature: their evidence is read from the trace (zero when a component pushed nowhere). */
export const createForgeSignature = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; renderId: string; feature: string; name: string; components: ComponentRef[] }) =>
    v.parse(v.strictObject({
      sessionId: idSchema, renderId: idSchema, feature: idSchema, name: (await validation()).nameSchema,
      components: v.pipe(v.array(componentRefSchema), v.minLength(1), v.maxLength(2000)),
    }), value))
  .handler(async ({ data }): Promise<Signature> => {
    const [store, { attribute }, { componentKey, decodeTrace }] = await Promise.all([
      storeOf(), import('~/plugins/model-studio/domain/attribution'), import('~/plugins/model-studio/domain/trace'),
    ])
    const render = await store.render(data.sessionId, data.renderId)
    const feature = render?.features.find((item) => item.id === data.feature)
    if (!render || !feature) throw new Error('That render or feature no longer exists.')
    const [header, bytes] = await Promise.all([store.readTraceHeader(data.sessionId, data.renderId), store.readTraceData(data.sessionId, data.renderId)])
    if (!header || !bytes) throw new Error('This render has no trace: trace it first.')
    const index = header.features.indexOf(feature.id)
    if (index < 0) throw new Error(`"${feature.name}" was not in the trace: trace the render again after dissecting it.`)
    const evidence = new Map(attribute(decodeTrace(header, bytes), index, { top: Number.MAX_SAFE_INTEGER }).ranked.map((item) => [componentKey(item.ref), item]))
    const components = data.components.map((ref) => {
      const found = evidence.get(componentKey(ref))
      return { ref, scale: 1, evidence: found ? { inside: found.inside, outside: found.outside, specificity: found.specificity, score: found.score } : { inside: 0, outside: 0, specificity: 0, score: 0 } }
    })
    const signature: Signature = { id: uuidv7(), name: data.name, feature: feature.name, components, source: { render: render.id }, causal: null, createdAt: Date.now() }
    await store.updateSession(data.sessionId, (session) => ({ ...session, signatures: [...session.signatures, signature] }))
    return signature
  })

/** What the forge screen edits by hand on a draft: its rank, its parts (signature and scale) and its save form. */
export const updateForgeDraft = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; draftId: string; patch: { rank?: number | null; parts?: { signature: string; scale: number }[]; form?: Partial<ForgeDraftForm> } }) => {
    const forge = await validation()
    return v.parse(v.strictObject({
      sessionId: idSchema, draftId: idSchema,
      patch: v.strictObject({
        rank: v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue((await policies()).studio.forge.rankMax)))),
        parts: v.optional(v.pipe(v.array(v.strictObject({ signature: idSchema, scale: v.pipe(v.number(), v.minValue(-2), v.maxValue(2)) })), v.maxLength(32))),
        form: v.optional(v.partial(forge.draftFormSchema)),
      }),
    }), value)
  })
  .handler(async ({ data }): Promise<{ ok: true }> => {
    const store = await storeOf()
    await store.updateSession(data.sessionId, (session) => {
      const draft = session.drafts.find((item) => item.id === data.draftId)
      if (!draft) throw new Error('This draft no longer exists.')
      const { parts, form, rank } = data.patch
      if (parts) for (const part of parts) if (!session.signatures.some((item) => item.id === part.signature)) throw new Error('A part names a signature this session does not have.')
      const next = {
        ...draft, ...(rank !== undefined ? { rank } : {}), ...(parts ? { parts } : {}), ...(form ? { form: { ...draft.form, ...form } } : {}), updatedAt: Date.now(),
      }
      return { ...session, drafts: session.drafts.map((item) => item.id === draft.id ? next : item) }
    })
    return { ok: true }
  })

/**
 * Starts a hunt: writes the hunt document and makes it the session's task, with the rack's LoRAs as its pool. The steps
 * (renders, rating, tracing, analysis) are driven by the agent's `hunt` tool, which rates by sight: ask Bit to carry it on.
 */
export const startForgeHunt = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; trait: string; rubric: string; phrase: string; prompts: string[]; budget: number }) => {
    const forge = await validation()
    const hunt = (await policies()).studio.hunt
    return v.parse(v.strictObject({
      sessionId: idSchema, trait: forge.nameSchema, rubric: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(2000)),
      phrase: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength((await policies()).validation.labelChars)),
      prompts: v.pipe(v.array(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(4000))), v.maxLength(200)),
      budget: v.pipe(v.number(), v.integer(), v.minValue(hunt.rendersMin), v.maxValue(hunt.rendersMax)),
    }), value)
  })
  .handler(async ({ data }): Promise<{ huntId: string }> => {
    const [store, policy] = await Promise.all([storeOf(), policies()])
    const session = await store.session(data.sessionId)
    if (!session) throw new Error('This session no longer exists.')
    if (session.task) throw new Error('This session is already running an explore or a hunt: stop it first.')
    const all = data.prompts.length ? data.prompts : [session.concept.prompt]
    if (!all[0].trim()) throw new Error('Give prompts that show the trait, or set the concept first.')
    const pool = [...new Set(session.rack.filter((lora) => !lora.muted).map((lora) => lora.sha256).filter(Boolean))]
    if (!pool.length) throw new Error('Put the LoRAs to vary on the rack first: they are the hunt\'s pool.')
    const reserve = Math.min(policy.studio.hunt.heldOut, Math.floor(all.length / 3))
    const now = Date.now()
    const id = uuidv7()
    await store.saveHunt(data.sessionId, {
      schemaVersion: 1, id, trait: data.trait, rubric: data.rubric, phrase: data.phrase, prompts: all, heldOut: all.slice(all.length - reserve), budget: data.budget,
      pool, renders: [], state: 'running', result: null, error: null, createdAt: now, updatedAt: now,
    })
    await store.updateSession(data.sessionId, (current) => ({ ...current, task: { kind: 'hunt', hunt: id, startedAt: now } }))
    return { huntId: id }
  })

/** Stops a hunt: its queued renders are cancelled, the document is marked stopped and the session is free of the task. */
export const stopForgeHunt = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; huntId: string }) => v.parse(v.strictObject({ sessionId: idSchema, huntId: idSchema }), value))
  .handler(async ({ data }): Promise<{ ok: true }> => {
    const [store, jobs] = await Promise.all([storeOf(), jobsOf()])
    const hunt = await store.hunt(data.sessionId, data.huntId)
    if (!hunt) throw new Error('This hunt no longer exists.')
    for (const renderId of hunt.renders) await jobs.cancel(data.sessionId, { renderId }).catch(() => 0)
    if (hunt.state === 'running' || hunt.state === 'analyzing') await store.updateHunt(data.sessionId, hunt.id, (current) => ({ ...current, state: 'stopped' }))
    await store.updateSession(data.sessionId, (session) => session.task?.kind === 'hunt' && session.task.hunt === hunt.id ? { ...session, task: null, lastTask: session.task } : session)
    return { ok: true }
  })

export const getForgeHunt = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; huntId: string }) => v.parse(v.strictObject({ sessionId: idSchema, huntId: idSchema }), value))
  .handler(async ({ data }): Promise<ForgeHunt | null> => (await storeOf()).hunt(data.sessionId, data.huntId))

/** A draft taking the hunt's signature whole (scale 1, exact rank); previews and the save form follow in the Forge screen. */
/**
 * Forge by hand (the Forge tab): a new draft taking the given signatures at scale 1, and two previews of the concept with
 * only the draft's components on. The source LoRAs come from the session's own rack and renders, by hash.
 */
export const forgeSignatures = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; signatures: string[] }) => v.parse(v.strictObject({ sessionId: idSchema, signatures: v.pipe(v.array(idSchema), v.minLength(1), v.maxLength(32)) }), value))
  .handler(async ({ data }): Promise<{ draft: string; previews: string[] }> => {
    const [store, jobs, plan, drafts] = await Promise.all([storeOf(), jobsOf(), import('~/plugins/model-studio/server/plan'), import('~/plugins/model-studio/server/drafts')])
    const session = await store.session(data.sessionId)
    if (!session) throw new Error('This session no longer exists.')
    const picked = data.signatures.map((id) => session.signatures.find((item) => item.id === id) ?? null)
    if (picked.some((item) => !item)) throw new Error('A signature is no longer in this session.')
    // the LoRAs the components come from, as rack entries: from the rack, else from the renders that were traced with them
    const known = new Map<string, RackLora>()
    for (const lora of session.rack) known.set(lora.sha256, lora)
    for (const summary of (await store.renders(data.sessionId)).slice().reverse()) {
      if (known.size && picked.every((item) => item!.components.every((component) => known.has(component.ref.sha256)))) break
      const render = await store.render(data.sessionId, summary.id)
      for (const lora of render?.recipe.rack ?? []) if (!known.has(lora.sha256)) known.set(lora.sha256, lora)
    }
    const shas = [...new Set(picked.flatMap((item) => item!.components.map((component) => component.ref.sha256)))]
    const sources = shas.map((sha256) => {
      const lora = known.get(sha256)
      if (!lora) throw new Error('A LoRA these signatures come from is not in this session any more.')
      return lora
    })
    // the first preview on the seed of the render the signature came from, so it sits next to that picture
    const origin = picked[0]!.source
    const source = 'render' in origin ? await store.render(data.sessionId, origin.render) : null
    return await drafts.createDraftWithPreviews({ store, jobs }, session, {
      parts: picked.map((item) => ({ signature: item!.id, scale: 1 })), extra: [], form: { name: picked.map((item) => item!.name).join(' + ') },
      sources, seeds: plan.seedsFor(2, source ? [source.recipe.seed] : []),
    })
  })

export const sendHuntToForge = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; huntId: string }) => v.parse(v.strictObject({ sessionId: idSchema, huntId: idSchema }), value))
  .handler(async ({ data }): Promise<{ draft: string }> => {
    const store = await storeOf()
    const hunt = await store.hunt(data.sessionId, data.huntId)
    const signature = hunt?.result?.signature
    if (!hunt || !signature) throw new Error('This hunt has not found a signature yet.')
    const id = uuidv7()
    const now = Date.now()
    await store.updateSession(data.sessionId, (session) => {
      if (!session.signatures.some((item) => item.id === signature)) throw new Error('The hunt\'s signature is no longer in this session.')
      const draft: ForgeDraft = {
        id, parts: [{ signature, scale: 1 }], extra: [], rank: null,
        form: { name: hunt.trait, description: '', triggers: [], tags: [], strength: 1, examples: [] }, previews: [], saved: null, createdAt: now, updatedAt: now,
      }
      return { ...session, drafts: [...session.drafts, draft] }
    })
    return { draft: id }
  })

// ---- URLs ---------------------------------------------------------------------------------

/** A render's picture as this tab fetches it (the tab session rides along, as on every image route); `thumb` for a thumbnail. */
export const forgeRenderUrl = (sessionId: string, renderId: string, thumb?: number) => withTabSession(renderImageUrl(sessionId, renderId, thumb))
export const forgeMaskUrl = (sessionId: string, renderId: string, featureId: string) => withTabSession(maskUrl(sessionId, renderId, featureId))
export const forgeTraceUrl = (sessionId: string, renderId: string) => withTabSession(traceUrl(sessionId, renderId))

// ---- Queries ----------------------------------------------------------------------------

export const forgeLibraryQuery = queryOptions({ queryKey: ['forge-library'], queryFn: () => getForgeLibrary(), meta: { reads: [resources.files('workspace', libraryFile())] } })
export const forgeSessionsQuery = queryOptions({ queryKey: ['forge-sessions'], queryFn: () => listForgeSessions(), meta: { reads: [resources.files('workspace', sessionsFolder())] } })

/**
 * A run event for a render that runs now brings its live progress into the session's queue; another run's event changes
 * nothing here (a render of this session that starts or ends writes its files, whose file event refetches). Every other
 * event is not patched (undefined), so the session refetches.
 */
const applyRun = applying<ForgeSessionView | undefined>((data, event) => {
  if (event.topic !== 'image.run' || !data) return undefined
  const job: ImageJob = event.payload
  if (!data.queue.running.some((item) => item.ownerId === job.ownerId)) return data
  return { ...data, queue: { ...data.queue, running: data.queue.running.map((item) => item.ownerId === job.ownerId ? { ...item, job } : item) } }
})

/** The session page's data: the session, its renders and the queue with each running render's live run. */
export function forgeSessionQuery(sessionId: string) {
  return queryOptions({
    queryKey: ['forge-session', sessionId],
    queryFn: () => getForgeSession({ data: { sessionId } }),
    meta: { reads: [resources.files('workspace', sessionFolder(sessionId)), resources.run('')], apply: applyRun },
  })
}

/** One render with its recipe, scores and features. */
export function forgeRenderQuery(sessionId: string, renderId: string) {
  return queryOptions({
    queryKey: ['forge-render', sessionId, renderId],
    queryFn: () => getForgeRender({ data: { sessionId, renderId } }),
    meta: { reads: [resources.files('workspace', renderFile(sessionId, renderId))] },
  })
}

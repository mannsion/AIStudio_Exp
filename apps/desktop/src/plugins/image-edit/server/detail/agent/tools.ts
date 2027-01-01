import * as v from 'valibot'
import { imageDetailBackend } from '../../context'
import { imageEditBackend } from '../../context'
import { checkSize } from '../../agent/tools'
import { visionOf } from './profile'
import { DETAIL_TAG_EXAMPLES } from '~/plugins/image-edit/contracts/agent-docs'
import { slotsFor } from '~/plugins/image-edit/domain/detail'
import {
  DETAIL_MAX_REFERENCES, detailReferenceImage, detailVersionImage,
  type DetailOrigin, type DetailReference, type DetailRequest, type DetailSession, type DetailVersion,
} from '~/plugins/image-edit/contracts/detail'
import type { EditSetup, ResizeFit } from '~/plugins/image-edit/contracts/types'
import type { StoredPicture } from '~/lib/pictures/types'
import { imageLibraryServerCapability } from '~/lib/plugins/capabilities/image-library'
import { planMove, type QwenMove } from '~/lib/image-inference/moves'
import { installedNamed, type ImageModelCatalog, type ImageModelOption } from '~/lib/image-inference/catalog'
import { treeLabel, type LoraStep } from '~/lib/image-inference/loras'
import { defineTool, type AgentToolResult, type JsonValue, once, useConfiguredTool } from '~/server/agents/tools'
import type { Toolset, ToolsetContext } from '~/server/agents/toolsets/types'
import { pictureForModel } from '~/server/agents/model-picture'
import { loraPolicyProblem } from '~/lib/image-inference/agent-use'
import { EDIT_ENGINE, editInferenceConfig, editSetupWords } from '~/plugins/image-edit/domain/edit-setup'

/** Image › Edit › Detail: the Detail agent's tools on one session (its main picture, references, queue and setup). */
const DOC = 'toolsets/image-detail'
const ENGINE = 'qwen-image'

const wordsOf = (count: number, one: string, many = `${one}s`) => `${count} ${count === 1 ? one : many}`
const sizeOf = (image: { width: number; height: number } | null) => image ? `${image.width}×${image.height}` : null
/** A reference as `{{name}}` says it, whether the model wrote the braces or not. */
const plainName = (text: string) => text.trim().replace(/^\{\{\s*|\s*\}\}$/g, '')
const NAME = /^[A-Za-z0-9_-]{1,32}$/
/** Copies any picture in through the picture registry (its PNG and the stored block it keeps); null when it is gone. */
const copyPicture = async (picture: { source: string; ref: string }) => {
  const [{ copyInto }, { activeFileStore }] = await Promise.all([import('~/server/pictures'), import('~/server/workspaces/session')])
  return copyInto(activeFileStore(), picture)
}

function register(context: ToolsetContext) {
  const limits = context.policies.validation
  const edit = context.policies.edit
  const sessionId = context.subject.id
  const backend = () => imageDetailBackend(context.services)
  const describe = (tool: string) => context.docs.render(DOC, `Tool: ${tool}`, {
    batch_max: String(edit.batchMax), strength: String(edit.enhance.strength), references_max: String(DETAIL_MAX_REFERENCES), ...DETAIL_TAG_EXAMPLES,
  })

  const versionRef = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.identifierChars))
  const fromInput = v.optional(versionRef)
  const textInput = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.longTextChars))
  const nameInput = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.nameChars))
  const seedInput = v.optional(v.pipe(v.number(), v.integer(), v.minValue(0)))
  const strengthInput = (max: number) => v.optional(v.pipe(v.number(), v.minValue(0), v.maxValue(max)))

  const sessionOf = async (): Promise<DetailSession> => {
    const session = await backend().store.session(sessionId)
    if (!session) throw new Error('This Detail session no longer exists.')
    return session
  }

  /**
   * The version a word or id means in the session: "main" (or "current"), "original", "latest" (the newest finished version),
   * "parent" (the main picture's parent) or a version's id.
   */
  const versionIn = (session: DetailSession, ref: string): DetailVersion | undefined => {
    const text = ref.trim()
    const word = text.toLowerCase()
    if (word === 'main' || word === 'current') return session.versions.find((item) => item.id === session.main)
    if (word === 'original') return session.versions.find((item) => item.id === session.original)
    if (word === 'latest' || word === 'newest' || word === 'last') return session.versions.findLast((item) => item.status === 'complete')
    if (word === 'parent') { const main = session.versions.find((item) => item.id === session.main); return session.versions.find((item) => item.id === main?.parentId) }
    return session.versions.find((item) => item.id === text)
  }
  const versionOf = (session: DetailSession, ref: string, finished = false): DetailVersion => {
    const version = versionIn(session, ref)
    if (!version) throw new Error(`This session has no version ${ref}. session lists the versions; "main", "original" and "latest" work too.`)
    if (finished && (version.status !== 'complete' || !version.image)) throw new Error(`Version ${version.id} is ${version.status}, so it has no picture to start from.`)
    return version
  }
  /** The version work starts from: `from`, else the main picture. */
  const startOf = (session: DetailSession, from: string | undefined): DetailVersion => {
    if (!session.main && !from) throw new Error('This session has no main picture yet: the user drops one onto it, or add_reference makes a reference first.')
    return versionOf(session, from ?? 'main', true)
  }
  const referenceIn = (session: DetailSession, ref: string): DetailReference | undefined => {
    const name = plainName(ref).toLowerCase()
    return session.references.find((item) => item.id === ref.trim() || item.name.toLowerCase() === name)
  }
  const referenceOf = (session: DetailSession, ref: string): DetailReference => {
    const found = referenceIn(session, ref)
    if (!found) throw new Error(`This session has no reference "${plainName(ref)}". ${session.references.length ? `The references are: ${session.references.map((item) => `{{${item.name}}}`).join(', ')}.` : 'It has none yet.'} add_reference makes one.`)
    return found
  }

  /** Which picture of the prompt is which, as the result tells the model (image 1 is always the picture being changed). */
  const imagesText = (start: DetailVersion, used: readonly DetailReference[]) =>
    [`image 1: the main picture (version ${start.id})`, ...used.map((reference, index) => `image ${index + 2}: {{${reference.name}}}`)]

  /** Queues a run of the request from the main picture (or `from`): `build` makes the request from the session and says which references it uses. */
  const queueRun = (toolCallId: string, input: { from?: string; count?: number; kind: string; noun: string }, build: (session: DetailSession) => { request: DetailRequest; used: DetailReference[]; label: string }): Promise<AgentToolResult> =>
    once(context, toolCallId, async () => {
      const session = await sessionOf()
      const start = startOf(session, input.from)
      const { request, used, label } = build(session)
      const count = input.count ?? 1
      if (count > edit.batchMax) throw new Error(`That is ${count} versions; one call queues at most ${edit.batchMax}. Split it into smaller calls.`)
      const { versionIds } = await backend().jobs.enqueue(sessionId, { from: start.id, request, count, label, by: 'agent' })
      const queued = await backend().store.session(sessionId)
      const started = versionIds.flatMap((id) => queued?.versions.find((item) => item.id === id) ?? [])
      context.record({ kind: input.kind, label: `Queued ${wordsOf(started.length, input.noun)}: ${label}`, status: 'done', detail: null, imageId: null, targetId: sessionId })
      return { output: {
        queued: started.length,
        versions: started.map((item) => ({ version: item.id, label: item.label })),
        from: start.id,
        images: imagesText(start, used),
        note: 'They run in the queue after this call; the queue tool shows progress. Each result is a new version of the main picture: make_main makes one the main picture.',
      } }
    })

  /** Queues a Qwen move: the shared recipe (src/lib/image-inference/moves.ts) plans it; a reference it names must exist in the session. */
  const queueMove = (toolCallId: string, input: { from?: string; seed?: number }, kind: string, move: QwenMove): Promise<AgentToolResult> =>
    queueRun(toolCallId, { from: input.from, kind, noun: 'move' }, (session) => {
      let plan
      try { plan = planMove(move) } catch (error) { throw new Error(error instanceof Error ? error.message : 'That move cannot run.') }
      const used = plan.references.map((name) => referenceOf(session, name))
      if (used.length > DETAIL_MAX_REFERENCES) throw new Error(`A run takes at most ${DETAIL_MAX_REFERENCES} references.`)
      return { request: { operation: 'move', move, seed: input.seed ?? null }, used, label: plan.label }
    })

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'session',
    description: describe('session'),
    input: v.strictObject({}),
    run: ({ toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { jobs } = backend()
      const session = await sessionOf()
      const queue = await jobs.state(sessionId)
      context.record({ kind: 'find', label: 'Read the session', status: 'done', detail: null, imageId: null, targetId: sessionId })
      const line = (version: DetailVersion) => ({
        id: version.id, parent: version.parentId, operation: version.operation, label: version.label, status: version.status, size: sizeOf(version.image), by: version.by,
        ...(version.used.length ? { used: version.used.map((item) => `{{${item.name}}}`) } : {}),
        ...(version.id === session.main ? { main: true } : {}), ...(version.id === session.original ? { original: true } : {}),
        ...(version.error ? { error: version.error } : {}),
      })
      return { output: {
        name: session.name, description: session.description || null, main: session.main, original: session.original,
        versions: session.versions.map(line),
        references: session.references.map((reference) => ({ name: reference.name, tag: `{{${reference.name}}}`, id: reference.id, note: reference.note || null, size: sizeOf(reference.image) })),
        queue: { waiting: queue.queued, running: queue.running.length, failed: queue.failed },
        setup: { model: session.setup.model || null, loras: session.setup.loras.length ? treeLabel(session.setup.loras) : 'none' },
      } }
    }),
  }))

  if (context.images) {
    useConfiguredTool(context, 'image-detail', defineTool({
      name: 'look', locked: true,
      description: describe('look'),
      input: v.strictObject({ picture: v.optional(versionRef) }),
      run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<AgentToolResult> => {
        const { store } = backend()
        const session = await sessionOf()
        const ref = data.picture ?? 'main'
        // a version (by id or word) first, then a reference (by {{name}} or id)
        const version = versionIn(session, ref)
        const reference = version ? undefined : referenceOf(session, ref)
        const image = version?.image ?? reference?.image ?? null
        const record: Record<string, JsonValue> = version
          ? {
            version: version.id, label: version.label, operation: version.operation, status: version.status, size: sizeOf(version.image), main: version.id === session.main, original: version.id === session.original,
            ...(version.request && 'instruction' in version.request ? { instruction: version.request.instruction } : {}),
          }
          : { reference: `{{${reference!.name}}}`, note: reference!.note || null, size: sizeOf(reference!.image) }
        if (!image || (version && version.status !== 'complete')) return { output: { ...record, note: 'This picture does not exist yet.' } }
        const bytes = version ? await store.readImage(sessionId, version.id) : await store.readReferenceImage(sessionId, reference!.id)
        if (!bytes) return { output: { ...record, note: 'This picture could not be read.' } }
        record.vision = await visionOf(version ? detailVersionImage(sessionId, version.id) : detailReferenceImage(sessionId, reference!.id), image)
        return { output: record, images: [pictureForModel(bytes, context.policies.agents.modelPictures)] }
      }),
    }))
  }

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'add_reference',
    description: describe('add_reference'),
    input: v.strictObject({
      name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(40)), note: v.optional(v.pipe(v.string(), v.maxLength(limits.nameChars))),
      // one source: a version of this session, a Bulk picture, a Scratchpad picture, or any picture (`source` and `ref` of a `picture` attachment)
      version: fromInput,
      source: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(64))), ref: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(1024))),
      board: v.optional(versionRef), stack: v.optional(versionRef), board_version: v.optional(versionRef),
      scratch_session: v.optional(versionRef), scratch_image: v.optional(versionRef),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { store } = backend()
      const session = await sessionOf()
      const name = plainName(data.name)
      if (!NAME.test(name)) throw new Error(`"${data.name}" cannot be a reference name: use 1 to 32 letters, digits, "-" or "_" (for example "hat"). Pick a plain word for the thing.`)
      if (referenceIn(session, name)) throw new Error(`A reference named {{${name}}} exists. Pick another name, or rename_reference/remove_reference the old one.`)
      const bulk = data.board && data.stack && data.board_version
      const scratch = data.scratch_session && data.scratch_image
      const attached = data.source && data.ref
      if ((data.source || data.ref) && !attached) throw new Error('A picture attachment needs both source and ref, as the attachment text gives them.')
      if ([Boolean(data.version), Boolean(bulk), Boolean(scratch), Boolean(attached)].filter(Boolean).length !== 1) {
        throw new Error('Name exactly one source: version (a version of this session), board + stack + board_version (an attached Bulk picture), scratch_session + scratch_image (an attached Make picture), or source + ref (any other attached picture). The attachment text in the request has these ids.')
      }
      let png: Uint8Array | null = null
      let origin: DetailOrigin
      let title = name
      let stored: StoredPicture | undefined
      if (attached) {
        // any picture: a copy through the picture registry, keeping what it knew (the path addDetailPictures takes)
        const copy = await copyPicture({ source: data.source!, ref: data.ref! })
        if (copy) { png = copy.png; stored = copy.stored }
        title = copy?.stored.lineage.at(-1)?.label.trim() || name
        origin = { by: 'picture', source: data.source!, ref: data.ref!, label: title }
      } else if (data.version) {
        const version = versionOf(session, data.version, true)
        png = await store.readImage(sessionId, version.id)
        origin = { by: 'version', versionId: version.id }
        title = version.label
      } else if (bulk) {
        png = await imageEditBackend(context.services).store.readImage(data.board!, data.stack!, data.board_version!).catch(() => null)
        origin = { by: 'bulk', boardId: data.board!, stackId: data.stack!, versionId: data.board_version! }
      } else {
        const library = await context.services.plugins.require(imageLibraryServerCapability)
        const meta = await library.metadata(data.scratch_session!, data.scratch_image!).catch(() => null)
        if (meta?.status === 'complete') png = await library.readImage(data.scratch_session!, data.scratch_image!).catch(() => null)
        origin = { by: 'library', sessionId: data.scratch_session!, imageId: data.scratch_image!, label: name }
      }
      if (!png) throw new Error('That picture has no image to read (it may be gone or unfinished). Check the ids in the attachment text, or session for this session\'s versions.')
      await store.importImage(sessionId, { png, name: title, origin, role: 'reference', referenceName: name, note: data.note?.trim() || undefined, ...(stored ? { picture: stored } : {}) })
      const made = referenceIn(await sessionOf(), name)
      if (!made) throw new Error('The reference could not be added. Try again.')
      context.record({ kind: 'reference', label: `Added the reference {{${made.name}}}`, status: 'done', detail: made.note || null, imageId: null, targetId: sessionId })
      return { output: { reference: made.name, tag: `{{${made.name}}}`, size: sizeOf(made.image), note: 'Its people and objects are being found; look shows them in a moment. Use {{' + made.name + '}} in an edit instruction.' } }
    }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'rename_reference',
    description: describe('rename_reference'),
    input: v.strictObject({ reference: nameInput, name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(40)) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const session = await sessionOf()
      const reference = referenceOf(session, data.reference)
      const name = plainName(data.name)
      if (!NAME.test(name)) throw new Error(`"${data.name}" cannot be a reference name: use 1 to 32 letters, digits, "-" or "_".`)
      const same = referenceIn(session, name)
      if (same && same.id !== reference.id) throw new Error(`A reference named {{${name}}} exists. Pick another name.`)
      await backend().store.renameReference(sessionId, reference.id, name)
      context.record({ kind: 'rename', label: `Renamed {{${reference.name}}} to {{${name}}}`, status: 'done', detail: null, imageId: null, targetId: sessionId })
      return { output: { reference: name, tag: `{{${name}}}`, was: reference.name } }
    }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'note_reference',
    description: describe('note_reference'),
    input: v.strictObject({ reference: nameInput, note: v.pipe(v.string(), v.maxLength(limits.longTextChars)) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const reference = referenceOf(await sessionOf(), data.reference)
      await backend().store.setReferenceNote(sessionId, reference.id, data.note.trim())
      context.record({ kind: 'rename', label: `Noted {{${reference.name}}}`, status: 'done', detail: data.note.trim() || null, imageId: null, targetId: sessionId })
      return { output: { reference: reference.name, note: data.note.trim() || null } }
    }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'remove_reference',
    description: describe('remove_reference'),
    input: v.strictObject({ reference: nameInput }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const reference = referenceOf(await sessionOf(), data.reference)
      await backend().store.removeReference(sessionId, reference.id)
      context.record({ kind: 'delete', label: `Removed the reference {{${reference.name}}}`, status: 'done', detail: null, imageId: null, targetId: sessionId })
      return { output: { removed: reference.name } }
    }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'edit',
    description: describe('edit'),
    input: v.strictObject({
      instruction: textInput, from: fromInput, keep_identity: v.optional(v.boolean()),
      count: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(edit.batchMax))),
      size: v.optional(v.pipe(v.string(), v.maxLength(32))), seed: seedInput,
    }),
    run: async ({ data, toolCallId }) => {
      if (data.seed !== undefined && (data.count ?? 1) > 1) return { output: 'A fixed seed makes identical versions; use count 1 with a seed, or leave the seed out for variations.' }
      const size = data.size ? checkSize(data.size, true) : undefined
      return queueRun(toolCallId, { from: data.from, count: data.count, kind: 'edit', noun: 'edit' }, (session) => {
        let slots: ReturnType<typeof slotsFor>
        try { slots = slotsFor(data.instruction, session.references) } catch (error) {
          const known = session.references.length ? `The references are: ${session.references.map((item) => `{{${item.name}}}`).join(', ')}.` : 'It has none yet.'
          throw new Error(`${error instanceof Error ? error.message : String(error)} ${known} add_reference makes one.`)
        }
        if (slots.used.length > DETAIL_MAX_REFERENCES) throw new Error(`The instruction uses ${slots.used.length} references; one edit takes at most ${DETAIL_MAX_REFERENCES}. Split it into several edits, one change each.`)
        return {
          request: { operation: 'edit', instruction: data.instruction, ...(data.keep_identity ? { keepIdentity: true } : {}), ...(size ? { size } : {}), seed: data.seed ?? null },
          used: slots.used, label: data.instruction.slice(0, 80),
        }
      })
    },
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'turn_camera',
    description: describe('turn_camera'),
    input: v.strictObject({
      view: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(40)), elevation: v.optional(v.picklist(['eye-level', 'elevated', 'high-angle', 'top-down'])),
      close_up: v.optional(v.boolean()), strength: strengthInput(1.5), from: fromInput, seed: seedInput,
    }),
    run: ({ data, toolCallId }) => queueMove(toolCallId, data, 'edit', {
      move: 'camera', view: /^-?\d+(\.\d+)?$/.test(data.view) ? Number(data.view) : data.view,
      ...(data.elevation ? { elevation: data.elevation } : {}), ...(data.close_up ? { closeUp: true } : {}), ...(data.strength !== undefined ? { strength: data.strength } : {}),
    }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'pose',
    description: describe('pose'),
    input: v.strictObject({ reference: nameInput, strength: strengthInput(2), from: fromInput, seed: seedInput }),
    run: ({ data, toolCallId }) => queueMove(toolCallId, data, 'edit', { move: 'pose', from: plainName(data.reference), ...(data.strength !== undefined ? { strength: data.strength } : {}) }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'restage',
    description: describe('restage'),
    input: v.strictObject({ reference: nameInput, guide: v.picklist(['depth', 'canny', 'lineart', 'scribble', 'pose']), prompt: textInput, strength: strengthInput(2), from: fromInput, seed: seedInput }),
    run: ({ data, toolCallId }) => queueMove(toolCallId, data, 'edit', { move: 'restage', from: plainName(data.reference), guide: data.guide, prompt: data.prompt, ...(data.strength !== undefined ? { strength: data.strength } : {}) }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'dress',
    description: describe('dress'),
    input: v.strictObject({ reference: nameInput, what: textInput, from: fromInput, seed: seedInput }),
    run: ({ data, toolCallId }) => queueMove(toolCallId, data, 'edit', { move: 'outfit', from: plainName(data.reference), what: data.what }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'relight',
    description: describe('relight'),
    input: v.strictObject({ light: textInput, from: fromInput, seed: seedInput }),
    run: ({ data, toolCallId }) => queueMove(toolCallId, data, 'edit', { move: 'relight', light: data.light }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'extend',
    description: describe('extend'),
    input: v.strictObject({ aspect: v.optional(v.pipe(v.string(), v.maxLength(16))), size: v.optional(v.pipe(v.string(), v.maxLength(32))), fill: v.optional(textInput), from: fromInput, seed: seedInput }),
    run: ({ data, toolCallId }) => queueMove(toolCallId, data, 'edit', {
      move: 'extend', ...(data.aspect ? { aspect: data.aspect } : {}), ...(data.size ? { size: data.size } : {}), ...(data.fill ? { fill: data.fill } : {}),
    }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'next_scene',
    description: describe('next_scene'),
    input: v.strictObject({ words: textInput, from: fromInput, seed: seedInput }),
    run: ({ data, toolCallId }) => queueMove(toolCallId, data, 'edit', { move: 'next-scene', words: data.words }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'enhance',
    description: describe('enhance'),
    input: v.strictObject({
      size: v.pipe(v.string(), v.maxLength(32)), strength: strengthInput(1), prompt: v.optional(textInput), upscaler: v.optional(v.picklist(['photo', 'art', 'kandinsky'])), from: fromInput, seed: seedInput,
    }),
    run: ({ data, toolCallId }) => {
      const size = checkSize(data.size, false)
      const strength = data.strength ?? edit.enhance.strength
      return queueRun(toolCallId, { from: data.from, kind: 'enhance', noun: 'enhancement' }, () => ({
        request: { operation: 'enhance', size, strength, ...(data.prompt ? { prompt: data.prompt } : {}), ...(data.upscaler ? { upscaler: data.upscaler } : {}), seed: data.seed ?? null },
        used: [], label: `Enhanced to ${size}`,
      }))
    },
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'resize',
    description: describe('resize'),
    input: v.strictObject({ size: v.pipe(v.string(), v.maxLength(32)), fit: v.optional(v.picklist(['contain', 'crop', 'stretch'])), from: fromInput }),
    run: ({ data, toolCallId }) => {
      const size = checkSize(data.size, false)
      const fit: ResizeFit = data.fit ?? 'contain'
      return queueRun(toolCallId, { from: data.from, kind: 'resize', noun: 'resize' }, () => ({ request: { operation: 'resize', size, fit }, used: [], label: `Resized to ${size}` }))
    },
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'make_main',
    description: describe('make_main'),
    input: v.strictObject({ version: versionRef }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const version = versionOf(await sessionOf(), data.version, true)
      await backend().store.makeMain(sessionId, version.id)
      context.record({ kind: 'pick', label: `Made "${version.label}" the main picture`, status: 'done', detail: null, imageId: null, targetId: sessionId })
      return { output: { main: version.id } }
    }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'undo',
    description: describe('undo'),
    input: v.strictObject({}),
    run: ({ toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const before = await sessionOf()
      const main = before.versions.find((item) => item.id === before.main)
      if (!main?.parentId) throw new Error('The main picture is the first one: there is nothing to undo.')
      await backend().store.undoMain(sessionId)
      const after = await sessionOf()
      context.record({ kind: 'pick', label: 'Undid the last change of the main picture', status: 'done', detail: null, imageId: null, targetId: sessionId })
      return { output: { main: after.main, undone: main.id } }
    }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'discard',
    description: describe('discard'),
    input: v.strictObject({ versions: v.pipe(v.array(versionRef), v.minLength(1), v.maxLength(edit.versionsMax)) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { store, jobs } = backend()
      const session = await sessionOf()
      const versions = data.versions.map((ref) => versionOf(session, ref))
      if (versions.some((version) => version.id === session.original)) throw new Error('The original cannot be discarded. Discard the other versions, or make another version the main picture with make_main.')
      // work still queued or running stops first, so nothing writes into a version that is gone
      for (const version of versions) if (version.status === 'queued' || version.status === 'running') await jobs.cancel(sessionId, [version.id])
      await store.discard(sessionId, versions.map((version) => version.id))
      const after = await sessionOf()
      context.record({ kind: 'delete', label: `Discarded ${wordsOf(versions.length, 'version')}`, status: 'done', detail: null, imageId: null, targetId: sessionId })
      return { output: { discarded: versions.length, main: after.main } }
    }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'queue',
    description: describe('queue'),
    input: v.strictObject({ wait: v.optional(v.pipe(v.number(), v.minValue(1))), stop: v.optional(v.boolean()) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { jobs } = backend()
      let stopped: number | null = null
      if (data.stop) stopped = await jobs.cancel(sessionId)
      // the queue answers at once: the agent never holds its turn waiting on work (`wait` is still accepted from older docs, and ignored)
      const state = await jobs.state(sessionId)
      const idle = !state.queued && !state.running.length
      context.record({ kind: 'queue', label: stopped !== null ? `Stopped ${wordsOf(stopped, 'job')}` : 'Looked at the queue', status: 'done', detail: null, imageId: null, targetId: sessionId })
      return { output: {
        waiting: state.queued, failed: state.failed, idle,
        running: state.running.map((item) => ({
          version: item.versionId, stage: item.job?.stage ?? null,
          progress: item.job?.progress ? `${item.job.progress.value}/${item.job.progress.max}` : null,
        })),
        ...(stopped !== null ? { stopped } : {}),
      } }
    }),
  }))

  /** The installed Qwen-Image 2.1 models and LoRAs; an unreadable library is an error the agent can read. */
  const catalogOf = async (): Promise<ImageModelCatalog> => {
    if (!context.services.imageCatalog) throw new Error('The model library is not available here.')
    const catalog = await context.services.imageCatalog(ENGINE)
    if (catalog.error) throw new Error(`The model library could not be read: ${catalog.error}`)
    return catalog
  }

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'models',
    description: describe('models'),
    input: v.strictObject({}),
    run: ({ toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const catalog = await catalogOf()
      const session = await sessionOf()
      const limit = context.policies.images.listModels
      const entry = (option: ImageModelOption) => ({ name: option.name, title: option.title, family: option.familyLabel ?? option.family, trigger_words: option.triggerWords })
      context.record({ kind: 'research', label: 'Looked at the Qwen-Image models', status: 'done', detail: null, imageId: null })
      return { output: {
        models: catalog.models.slice(0, limit).map(entry),
        ...(catalog.models.length > limit ? { more_models: catalog.models.length - limit } : {}),
        loras: catalog.loras.slice(0, limit).map(entry),
        ...(catalog.loras.length > limit ? { more_loras: catalog.loras.length - limit } : {}),
        default_model: catalog.defaultModel,
        setup: { model: session.setup.model || null, loras: session.setup.loras.length ? treeLabel(session.setup.loras) : 'none' },
      } }
    }),
  }))

  useConfiguredTool(context, 'image-detail', defineTool({
    name: 'setup',
    description: describe('setup'),
    input: v.strictObject({
      model: v.optional(v.pipe(v.string(), v.maxLength(limits.pathChars))),
      loras: v.optional(v.array(v.strictObject({ name: v.pipe(v.string(), v.maxLength(limits.pathChars)), strength: v.optional(v.number()) }))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      if (data.model === undefined && data.loras === undefined) return { output: { ok: false, error: 'Nothing to change: give model or loras.' } }
      const session = await sessionOf()
      const catalog = await catalogOf()
      let model = session.setup.model
      if (data.model !== undefined) {
        const wanted = data.model.trim()
        if (!wanted || wanted.toLowerCase() === 'default') model = ''
        else {
          const name = installedNamed(catalog.models, wanted)
          if (!name) throw new Error(`No installed Qwen-Image model named "${wanted}". The models tool lists the installed ones.`)
          model = name
        }
      }
      let loras: LoraStep[] = session.setup.loras
      let defaulted: string[] = []
      if (data.loras !== undefined) {
        // LoRAs the user fixed (keep) or turned off (none) in /config are not the agent's to change
        const refused = loraPolicyProblem(context.imageInference?.agent, 'setup\'s loras')
        if (refused) return { output: { ok: false, error: refused } }
        const bounds = limits.loraStrength
        const picks: LoraStep[] = []
        defaulted = []
        for (const item of data.loras) {
          if (item.strength !== undefined && (item.strength < bounds.min || item.strength > bounds.max)) throw new Error(`The LoRA strength of ${item.name} must be between ${bounds.min} and ${bounds.max}.`)
          const name = installedNamed(catalog.loras, item.name)
          if (!name) throw new Error(`No installed LoRA named "${item.name}" that fits Qwen-Image 2.1. The models tool lists the installed ones.`)
          if (picks.some((pick) => pick.kind === 'base' && pick.name === name)) throw new Error(`The LoRA ${name} is listed twice.`)
          // an omitted strength is stored as null: it follows the page's recommendation (clamped to the policy), else the policy default
          const recommended = catalog.loras.find((option) => option.name === name)?.strength?.recommended
          const followed = Math.min(bounds.max, Math.max(bounds.min, typeof recommended === 'number' && Number.isFinite(recommended) ? Math.round(recommended * 100) / 100 : bounds.default))
          if (item.strength === undefined) defaulted.push(`${name} follows ${typeof recommended === 'number' ? 'its page' : 'the default'} at ${followed}`)
          picks.push({ kind: 'base', name, strength: item.strength ?? null })
        }
        loras = picks
      }
      const setup: EditSetup = { ...session.setup, model, loras }
      await backend().store.updateSession(sessionId, { setup })
      const words = editSetupWords(setup, editInferenceConfig(setup, await (await import('~/server/picture-setup/workspace')).workspacePictureLevels(EDIT_ENGINE)))
      context.record({ kind: 'setup', label: 'Set the session\'s model and LoRAs', status: 'done', detail: words, imageId: null, targetId: sessionId })
      return { output: { ok: true, setup: words, ...(defaulted.length ? { strength: `Without a strength: ${defaulted.join('; ')}.` } : {}) } }
    }),
  }))
}

export const imageDetailToolset: Toolset = {
  id: 'image-detail',
  instructions: (context) => context.docs.render(DOC, 'Instructions', { images: context.images, references_max: String(DETAIL_MAX_REFERENCES), ...DETAIL_TAG_EXAMPLES }),
  register,
}

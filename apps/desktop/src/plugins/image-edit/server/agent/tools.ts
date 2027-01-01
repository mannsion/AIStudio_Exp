import * as v from 'valibot'
import { imageEditBackend } from '../context'
import { filterStacks } from '~/plugins/image-edit/domain/stacks'
import type { EditControl, EditKeep, EditRequest, EditStack, EditStackFilter, EditStackSummary, EditThen, EditVersion, EditWork, ResizeFit } from '~/plugins/image-edit/contracts/types'
import { installedNamed, type ImageModelCatalog, type ImageModelOption } from '~/lib/image-inference/catalog'
import type { LoraStep } from '~/lib/image-inference/loras'
import { treeLabel } from '~/lib/image-inference/loras'
import { loraPolicyProblem } from '~/lib/image-inference/agent-use'
import { EDIT_ENGINE, editInferenceConfig, editSetupWords } from '~/plugins/image-edit/domain/edit-setup'
import { controlArgumentSchema, controlFromArgument } from '~/lib/image-inference/control-schema'
import { uuidv7 } from '~/lib/ids'
import { defineTool, type AgentToolResult, type JsonValue, once, useConfiguredTool } from '~/server/agents/tools'
import type { Toolset, ToolsetContext } from '~/server/agents/toolsets/types'
import { pictureForModel } from '~/server/agents/model-picture'

/** Image edit: the edit agent's tools on one board (stacks, versions, the work queue, the board's setup). */
const DOC = 'toolsets/image-edit'
const ENGINE = 'qwen-image'

/** The selector words that mean a filter of the board's stacks ("dropped" are the ones brought in from outside AIStudio). */
const SELECTORS: Record<string, EditStackFilter> = { all: 'all', dropped: 'file', library: 'library', split: 'split', edited: 'edited', failed: 'failed', queued: 'queued' }

/**
 * The stacks a list of selectors means, in the gallery's order (newest first): ids, exact names (when unique) or selector
 * words. More than `cap` are cut off (`capped` says how many were left out). A selector that matches nothing is an error.
 */
export function resolveStacks(selectors: readonly string[], summaries: readonly EditStackSummary[], cap: number): { ids: string[]; capped: number } {
  const wanted = new Set<string>()
  for (const raw of selectors) {
    const text = raw.trim()
    const word = SELECTORS[text.toLowerCase()]
    if (word) {
      for (const stack of filterStacks(summaries, word)) wanted.add(stack.id)
      continue
    }
    const byId = summaries.find((stack) => stack.id === text)
    if (byId) { wanted.add(byId.id); continue }
    const named = summaries.filter((stack) => stack.name.toLowerCase() === text.toLowerCase())
    if (named.length === 1) { wanted.add(named[0]!.id); continue }
    if (named.length > 1) throw new Error(`"${text}" is the name of ${named.length} stacks: give the id (${named.map((stack) => stack.id).join(', ')}).`)
    throw new Error(`There is no stack "${text}" on this board. Use a stack id, or one of: ${Object.keys(SELECTORS).join(', ')}.`)
  }
  const ordered = summaries.filter((stack) => wanted.has(stack.id)).map((stack) => stack.id)
  return { ids: ordered.slice(0, cap), capped: Math.max(0, ordered.length - cap) }
}

/**
 * A size as the planners read it, normalized ("2048x2048", "2x", "4096", "16:9", "same"); else why not. Shapes ("16:9")
 * only suit edits and fills: resizing and enhancing need a box, a scale or a longest side.
 */
export function checkSize(text: string, shapes: boolean): string {
  const size = text.trim().toLowerCase().replace(/\s+/g, '').replace('×', 'x')
  if (size === 'same' || /^\d{2,5}x\d{2,5}$/.test(size) || /^\d+(\.\d+)?x$/.test(size) || /^\d{2,5}$/.test(size)) return size
  if (/^\d+:\d+$/.test(size)) {
    if (shapes) return size
    throw new Error(`A shape like "${text}" needs a size here: use a box ("2048x2048"), a scale ("2x") or a longest side ("4096").`)
  }
  throw new Error(`"${text}" is not a size. Use "2048x2048" (a box), "2x" (a scale), "4096" (the longest side), "same"${shapes ? ' or a shape like "16:9"' : ''}.`)
}

const IMPROVED_REFUSAL = 'An improved version cannot be edited: edit the picture it improves.'
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

const wordsOf = (count: number, one: string, many = `${one}s`) => `${count} ${count === 1 ? one : many}`
const sizeOf = (image: { width: number; height: number } | null) => image ? `${image.width}×${image.height}` : null

function register(context: ToolsetContext) {
  const limits = context.policies.validation
  const edit = context.policies.edit
  const boardId = context.subject.id
  const backend = () => imageEditBackend(context.services)
  const describe = (tool: string) => context.docs.render(DOC, `Tool: ${tool}`, {
    shots_max: String(edit.shotsMax), batch_max: String(edit.batchMax), strength: String(edit.enhance.strength),
  })

  const stackRef = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.nameChars))
  const versionRef = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.identifierChars))
  const stacksInput = v.pipe(v.array(stackRef), v.minLength(1), v.maxLength(500))
  const thenInput = v.optional(v.picklist(['none', 'pick', 'original', 'replace']))
  const fromInput = v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.identifierChars)))
  const seedInput = v.optional(v.pipe(v.number(), v.integer(), v.minValue(0)))
  const textInput = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.longTextChars))
  const fitInput = v.optional(v.picklist(['contain', 'crop', 'stretch']))

  /**
   * What a reference points at on this board: a stack (its id or unique name), or one version of one (any version's id:
   * the picture it belongs to, at that version). Stacks read once are kept for the rest of the call.
   */
  const read = new Map<string, Promise<EditStack | null>>()
  const loaded = (id: string) => {
    let found = read.get(id)
    if (!found) read.set(id, found = backend().store.stack(boardId, id))
    return found
  }
  const locate = async (ref: string): Promise<{ stack: EditStack; version: EditVersion | null }> => {
    const text = ref.trim()
    const direct = UUID.test(text) ? await loaded(text) : null
    if (direct) return { stack: direct, version: null }
    const summaries = await backend().store.stacks(boardId)
    if (UUID.test(text)) {
      // a version's id: the stacks whose face or original it is first, then every other stack
      const likely = summaries.filter((summary) => summary.face?.versionId === text || summary.original === text)
      for (const summary of [...likely, ...summaries.filter((item) => !likely.includes(item))]) {
        const stack = await loaded(summary.id)
        const version = stack?.versions.find((item) => item.id === text)
        if (stack && version) return { stack, version }
      }
      throw new Error(`There is no picture or version ${text} on this board. images lists the pictures and history a picture's versions.`)
    }
    const named = summaries.filter((summary) => summary.name.toLowerCase() === text.toLowerCase())
    if (named.length > 1) throw new Error(`"${text}" is the name of ${named.length} pictures: give the id (${named.map((summary) => summary.id).join(', ')}).`)
    const stack = named[0] ? await loaded(named[0].id) : null
    if (!stack) throw new Error(`There is no picture "${text}" on this board. Use a picture's id or a version's id, or one of: ${Object.keys(SELECTORS).join(', ')}.`)
    return { stack, version: null }
  }
  /** One stack of this board by its id, unique name, or the id of any of its versions. */
  const stackOf = async (ref: string): Promise<EditStack> => (await locate(ref)).stack
  /** A stack and the version a call names: `version` when given, else the version `ref` itself names, else `fallback` (or none). */
  const targetOf = async (ref: string, version: string | undefined, fallback?: (stack: EditStack) => string): Promise<{ stack: EditStack; version: EditVersion }> => {
    const found = await locate(ref)
    if (version) {
      const own = versionIn(found.stack, version)
      if (own) return { stack: found.stack, version: own }
      // a version (or picture) of another picture than the one named: that one
      const elsewhere = UUID.test(version.trim()) ? await locate(version).catch(() => null) : null
      if (elsewhere) return { stack: elsewhere.stack, version: elsewhere.version ?? versionOf(elsewhere.stack, 'pick') }
      return { stack: found.stack, version: versionOf(found.stack, version) }
    }
    if (found.version) return { stack: found.stack, version: found.version }
    const id = fallback?.(found.stack)
    if (!id) throw new Error(`Name the version of "${found.stack.name}": its id from history, or "pick", "original" or "latest" (a version's id alone also works as the picture).`)
    return { stack: found.stack, version: versionOf(found.stack, id) }
  }

  /** A version of a stack by id; the picture it holds must exist (complete) when `finished` is set. */
  /**
   * The version a reference means in a stack: a version's id; the stack's own id, "pick", "current" or "face" (its pick);
   * "original"; "latest", "newest" or "last" (the newest finished version of its history). Undefined for anything else.
   */
  const versionIn = (stack: EditStack, ref: string): EditVersion | undefined => {
    const text = ref.trim()
    const word = text.toLowerCase()
    if (text === stack.id || word === 'pick' || word === 'current' || word === 'face') return stack.versions.find((item) => item.id === stack.pick)
    if (word === 'original') return stack.versions.find((item) => item.id === stack.original)
    if (word === 'latest' || word === 'newest' || word === 'last') return stack.versions.findLast((item) => !item.improved && item.status === 'complete')
    return stack.versions.find((item) => item.id === text)
  }

  const versionOf = (stack: EditStack, ref: string, finished = false) => {
    const version = versionIn(stack, ref)
    if (!version) throw new Error(`"${stack.name}" (${stack.id}) has no version ${ref}. history lists its versions; "pick", "original" and "latest" work too.`)
    if (finished && version.status !== 'complete') throw new Error(`Version ${version.id} of "${stack.name}" is ${version.status}, so it has no picture to start from.`)
    return version
  }

  /** The version work starts from: the pick (default), the original, the latest, or a version of that stack; never an improved one. */
  const startOf = (stack: EditStack, from: string | undefined): string => {
    const version = versionOf(stack, from ?? 'pick', true)
    if (version.improved) throw new Error(IMPROVED_REFUSAL)
    return version.id
  }

  /** Queues `requests(stack)` on each selected stack as one batch. */
  const queueWork = async (
    toolCallId: string,
    input: { stacks: string[]; from?: string; then?: EditThen },
    requests: (stack: EditStack) => EditRequest[],
    kind: 'edit' | 'fill' | 'resize' | 'enhance',
    noun: string,
  ): Promise<AgentToolResult> => once(context, toolCallId, async () => {
    const { store, jobs } = backend()
    // what to work on: selector words, pictures (from their pick, or `from`), and versions (each from itself)
    const summaries = await store.stacks(boardId)
    const targets: { stackId: string; from: string | null }[] = []
    const add = (stackId: string, from: string | null) => { if (!targets.some((item) => item.stackId === stackId && item.from === from)) targets.push({ stackId, from }) }
    for (const raw of input.stacks) {
      const word = SELECTORS[raw.trim().toLowerCase()]
      if (word) { for (const stack of filterStacks(summaries, word)) add(stack.id, null); continue }
      const found = await locate(raw)
      add(found.stack.id, found.version?.id ?? null)
    }
    // a version's id as `from` belongs to one picture: that picture starts from it (and is worked on even when not listed)
    let fromVersion: { stackId: string; id: string } | null = null
    if (input.from && UUID.test(input.from.trim())) {
      const found = await locate(input.from)
      if (found.version) {
        fromVersion = { stackId: found.stack.id, id: found.version.id }
        if (!targets.some((item) => item.stackId === found.stack.id)) add(found.stack.id, null)
      }
    }
    if (!targets.length) return { output: 'No picture matches: nothing was queued. images lists the pictures.' }
    const capped = Math.max(0, targets.length - edit.batchMax)
    const batch = uuidv7()
    const work: (EditWork & { text: string })[] = []
    const names: string[] = []
    let losing = 0
    for (const target of targets.slice(0, edit.batchMax)) {
      const stack = await stackOf(target.stackId)
      names.push(stack.name)
      // work on the picture itself (not an improved enhancement) drops the stack's improved versions
      if (!(kind === 'enhance' && (input.then ?? 'none') === 'none')) losing += stack.versions.filter((item) => item.improved).length
      const own = target.from ?? (fromVersion?.stackId === stack.id ? fromVersion.id : null)
      const from = own ? startOf(stack, own) : startOf(stack, fromVersion ? undefined : input.from)
      for (const request of requests(stack)) {
        const text = request.operation === 'edit' || request.operation === 'fill' ? request.instruction.slice(0, 80) : `${kind === 'resize' ? 'Resized' : 'Enhanced'} to ${request.size}`
        work.push({ stackId: stack.id, from, request, then: input.then ?? 'none', batch, by: 'agent', text })
      }
    }
    if (work.length > edit.batchMax) throw new Error(`That is ${work.length} versions; one call queues at most ${edit.batchMax}. Split it into smaller calls.`)
    const started = await jobs.enqueue(boardId, work.map(({ text: _text, ...rest }) => rest))
    const where = names.length === 1 ? names[0]! : wordsOf(names.length, 'picture')
    context.record({ kind, label: `Queued ${wordsOf(work.length, noun)} on ${where}`, status: 'done', detail: capped ? `${capped} more stacks left out (batch limit)` : null, imageId: null, targetId: boardId })
    const shown = started.slice(0, 50)
    return { output: {
      queued: started.length, batch,
      versions: shown.map((item, index) => ({ stack: item.stackId, version: item.versionId, label: work[index]?.text ?? '' })),
      ...(started.length > shown.length ? { more_versions: started.length - shown.length } : {}),
      ...(capped ? { capped: `${capped} matching stacks were left out: one call covers at most ${edit.batchMax}. Call again for the rest.` } : {}),
      ...(losing ? { improved_dropped: `${wordsOf(losing, 'improved version')} of these pictures go, because the picture itself is being changed. Enhance again afterwards if they are wanted.` } : {}),
      note: 'They run in the queue after this call; the queue tool shows progress.',
    } }
  })

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'images',
    description: describe('images'),
    input: v.strictObject({
      filter: v.optional(v.picklist(['all', 'file', 'library', 'split', 'edited', 'queued', 'failed'])), query: v.optional(v.pipe(v.string(), v.maxLength(limits.queryChars))),
      offset: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))), limit: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(edit.batchMax))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const found = filterStacks(await backend().store.stacks(boardId), data.filter ?? 'all', data.query ?? '')
      const offset = data.offset ?? 0, limit = data.limit ?? context.policies.agents.searchDefault
      const page = found.slice(offset, offset + limit)
      context.record({ kind: 'find', label: 'Looked through the pictures', status: 'done', detail: data.query ?? data.filter ?? null, imageId: null })
      return { output: {
        total: found.length,
        stacks: page.map((stack) => ({
          id: stack.id, name: stack.name, origin: stack.origin, size: sizeOf(stack.face), versions: stack.versions, improved: stack.improved, queued: stack.queued, failed: stack.failed,
          pick: stack.face?.versionId ?? null, original: stack.original,
        })),
        ...(found.length > offset + page.length ? { next_offset: offset + page.length } : {}),
      } }
    }),
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'history',
    description: describe('history'),
    input: v.strictObject({ stack: stackRef }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const stack = await stackOf(data.stack)
      const line = (version: EditStack['versions'][number]) => ({
        id: version.id, parent: version.parentId, operation: version.operation, label: version.label, status: version.status, size: sizeOf(version.image),
        ...(version.id === stack.original ? { original: true } : {}), ...(version.id === stack.pick ? { pick: true } : {}),
        ...(version.error ? { error: version.error } : {}),
      })
      return { output: {
        stack: stack.id, name: stack.name, original: stack.original, pick: stack.pick,
        versions: stack.versions.filter((version) => !version.improved).map(line),
        // improved versions (enhancements kept apart): outputs, not editable, lost when the picture is edited
        improved: stack.versions.filter((version) => version.improved).map(line),
      } }
    }),
  }))

  if (context.images) {
    useConfiguredTool(context, 'image-edit', defineTool({
      name: 'look', locked: true,
      description: describe('look'),
      input: v.strictObject({ stack: stackRef, version: v.optional(versionRef) }),
      run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<AgentToolResult> => {
        const { stack, version } = await targetOf(data.stack, data.version, (found) => found.pick)
        const request = version.request
        const record: Record<string, JsonValue> = {
          stack: stack.id, name: stack.name, version: version.id, label: version.label, operation: version.operation, status: version.status,
          size: sizeOf(version.image), original: version.id === stack.original, pick: version.id === stack.pick,
          ...(request && 'instruction' in request ? { instruction: request.instruction } : {}),
        }
        const bytes = version.status === 'complete' ? await backend().store.readImage(boardId, stack.id, version.id) : null
        if (!bytes) return { output: { ...record, note: 'This version has no picture.' } }
        return { output: record, images: [pictureForModel(bytes, context.policies.agents.modelPictures)] }
      }),
    }))
  }

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'edit',
    description: describe('edit'),
    input: v.strictObject({
      stacks: stacksInput, from: fromInput, instruction: v.optional(textInput),
      instructions: v.optional(v.pipe(v.array(textInput), v.minLength(1), v.maxLength(edit.shotsMax))),
      count: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(edit.batchMax))),
      reference: v.optional(v.strictObject({ stack: stackRef, version: v.optional(versionRef) })),
      // ControlNet: the picture (a stack's pick or a version; `{}`: the picture being edited) or a pose steers the edit
      control: v.optional(controlArgumentSchema(v.strictObject({ stack: v.optional(stackRef), version: v.optional(versionRef) }))),
      size: v.optional(v.pipe(v.string(), v.maxLength(32))), fit: v.optional(v.picklist(['extend', 'crop', 'reframe'])), seed: seedInput, then: thenInput,
    }),
    run: async ({ data, toolCallId }) => {
      const list = data.instructions ?? (data.instruction ? [data.instruction] : [])
      if (data.instruction && data.instructions) return { output: 'Give instruction or instructions, not both.' }
      if (!list.length) return { output: 'Say what to change: instruction (one edit) or instructions (a list of edits, one version each).' }
      const count = data.count ?? 1
      if (data.seed !== undefined && count > 1) return { output: 'A fixed seed makes identical versions; use count 1 with a seed, or leave the seed out for variations.' }
      const size = data.size ? checkSize(data.size, true) : undefined
      let reference: { stackId: string; versionId: string } | null = null
      if (data.reference) {
        const { stack: other, version } = await targetOf(data.reference.stack, data.reference.version, (found) => found.pick)
        reference = { stackId: other.id, versionId: startOf(other, version.id) }
      }
      let control: EditControl | undefined
      if (data.control) {
        const resolved = controlFromArgument({ ...data.control, picture: data.control.pose ? data.control.picture : data.control.picture ?? {} })
        let picture: { stackId: string; versionId: string } | null = null
        if (resolved.picture?.stack) {
          const { stack: other, version } = await targetOf(resolved.picture.stack, resolved.picture.version, (found) => found.pick)
          picture = { stackId: other.id, versionId: startOf(other, version.id) }
        } else if (resolved.picture?.version) return { output: 'control.picture names a version without its stack; give stack and version, or {} for the picture being edited.' }
        control = { ...resolved.control, picture }
      }
      return queueWork(toolCallId, data, () => list.flatMap((instruction) => Array.from({ length: count }, (): EditRequest =>
        ({ operation: 'edit', instruction, size, fit: data.fit, reference, seed: data.seed ?? null, ...(control ? { control } : {}) }))), 'edit', 'edit')
    },
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'fill',
    description: describe('fill'),
    input: v.strictObject({ stacks: stacksInput, size: v.pipe(v.string(), v.maxLength(32)), instruction: textInput, from: fromInput, then: thenInput }),
    run: async ({ data, toolCallId }) => {
      const size = checkSize(data.size, true)
      return queueWork(toolCallId, data, () => [{ operation: 'fill', instruction: data.instruction, size }], 'fill', 'fill')
    },
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'resize',
    description: describe('resize'),
    input: v.strictObject({ stacks: stacksInput, size: v.pipe(v.string(), v.maxLength(32)), fit: fitInput, from: fromInput, then: thenInput }),
    run: async ({ data, toolCallId }) => {
      const size = checkSize(data.size, false)
      const fit: ResizeFit = data.fit ?? 'contain'
      return queueWork(toolCallId, data, () => [{ operation: 'resize', size, fit }], 'resize', 'resize')
    },
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'enhance',
    description: describe('enhance'),
    input: v.strictObject({
      stacks: stacksInput, size: v.pipe(v.string(), v.maxLength(32)), fit: fitInput, strength: v.optional(v.pipe(v.number(), v.minValue(0), v.maxValue(1))),
      prompt: v.optional(textInput), upscaler: v.optional(v.picklist(['photo', 'art', 'kandinsky'])), from: fromInput, then: thenInput,
    }),
    run: async ({ data, toolCallId }) => {
      if (data.then === 'pick') return { output: 'An improved version is an output, not a version to work from: it cannot be picked. Leave then out to keep it as an improved version, or use "original" or "replace" to make the enhancement the picture itself.' }
      const size = checkSize(data.size, false)
      const fit: ResizeFit = data.fit ?? 'contain'
      const strength = data.strength ?? edit.enhance.strength
      return queueWork(toolCallId, data, () => [{ operation: 'enhance', size, fit, strength, ...(data.upscaler ? { upscaler: data.upscaler } : {}), ...(data.prompt ? { prompt: data.prompt } : {}) }], 'enhance', 'enhancement')
    },
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'pick',
    description: describe('pick'),
    input: v.strictObject({ stack: stackRef, version: v.optional(versionRef) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { stack, version: named } = await targetOf(data.stack, data.version)
      const version = versionOf(stack, named.id, true)
      if (version.improved) throw new Error('An improved version is an output, not a version to work from: it cannot be picked. make_original turns it into the original.')
      await backend().store.pick(boardId, stack.id, version.id)
      context.record({ kind: 'pick', label: `Picked "${version.label}" for ${stack.name}`, status: 'done', detail: null, imageId: null, targetId: boardId })
      return { output: { stack: stack.id, pick: version.id } }
    }),
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'make_original',
    description: describe('make_original'),
    input: v.strictObject({ stack: stackRef, version: v.optional(versionRef), replace: v.optional(v.boolean()) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { stack, version: named } = await targetOf(data.stack, data.version)
      const version = versionOf(stack, named.id, true)
      const replace = data.replace === true
      await backend().store.makeOriginal(boardId, stack.id, version.id, replace)
      context.record({ kind: 'original', label: `Made "${version.label}" the original of ${stack.name}`, status: 'done', detail: replace ? 'the old original was deleted' : null, imageId: null, targetId: boardId })
      return { output: { stack: stack.id, original: version.id, replaced: replace } }
    }),
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'discard',
    description: describe('discard'),
    input: v.strictObject({ stack: stackRef, versions: v.optional(v.pipe(v.array(versionRef), v.minLength(1), v.maxLength(edit.versionsMax))) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { store, jobs } = backend()
      const found = await locate(data.stack)
      const stack = found.stack
      const ids = data.versions ?? (found.version ? [found.version.id] : [])
      if (!ids.length) throw new Error(`Name the versions of "${stack.name}" to discard: their ids from history (or pass a version's id as the picture).`)
      const versions = ids.map((id) => versionOf(stack, id))
      if (versions.some((version) => version.id === stack.original)) throw new Error('The original cannot be discarded: make another version the original first (make_original).')
      // work still queued or running stops first, so nothing writes into a version that is gone
      for (const version of versions) if (version.status === 'queued' || version.status === 'running') await jobs.cancel(boardId, { stackId: stack.id, versionId: version.id })
      const after = await store.discard(boardId, stack.id, versions.map((version) => version.id))
      context.record({ kind: 'delete', label: `Discarded ${wordsOf(versions.length, 'version')} of ${stack.name}`, status: 'done', detail: null, imageId: null, targetId: boardId })
      return { output: { stack: stack.id, discarded: versions.length, pick: after.pick, original: after.original } }
    }),
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'prune',
    description: describe('prune'),
    input: v.strictObject({ stacks: stacksInput, keep: v.optional(v.picklist(['original', 'pick'])) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { store } = backend()
      const keep: EditKeep = data.keep ?? 'original'
      const summaries = await store.stacks(boardId)
      // the pictures meant: selector words, pictures, and versions (a version's id means its picture)
      const wanted = new Set<string>()
      for (const raw of data.stacks) {
        const word = SELECTORS[raw.trim().toLowerCase()]
        if (word) for (const stack of filterStacks(summaries, word)) wanted.add(stack.id)
        else wanted.add((await locate(raw)).stack.id)
      }
      // what work still queued or running needs, anywhere on the board: the versions it starts from and refers to
      const needed = new Set<string>()
      for (const { version } of await store.pending(boardId)) {
        if (version.parentId) needed.add(version.parentId)
        if (version.request?.operation === 'edit' && version.request.reference) needed.add(version.request.reference.versionId)
      }
      let pictures = 0, removed = 0, left = 0, rest = 0
      for (const summary of summaries) {
        if (!wanted.has(summary.id)) continue
        // only pictures that lose something count toward the limit, so calling again carries on where this call stopped
        if (pictures >= edit.batchMax) { rest++; continue }
        const result = await store.prune(boardId, summary.id, keep, needed)
        if (result.removed) { pictures++; removed += result.removed }
        left += result.left
      }
      const kept = keep === 'original' ? 'originals' : 'originals and picks'
      context.record({ kind: 'delete', label: `Kept only the ${kept} of ${wordsOf(pictures, 'picture')}`, status: 'done', detail: `${wordsOf(removed, 'version')} thrown out`, imageId: null, targetId: boardId })
      return { output: {
        pictures, removed, kept: keep === 'original' ? "each picture's original" : "each picture's original and pick",
        ...(left ? { left: `${wordsOf(left, 'other version')} stayed: work still queued or running, and the versions it starts from. Prune again once the queue is done, or stop that work first (queue with stop).` } : {}),
        ...(rest ? { capped: `${wordsOf(rest, 'more picture')} not pruned yet: one call prunes at most ${edit.batchMax}. Call again with the same stacks to carry on.` } : {}),
      } }
    }),
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'split',
    description: describe('split'),
    input: v.strictObject({ stack: stackRef, version: v.optional(versionRef) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { stack, version: named } = await targetOf(data.stack, data.version)
      const version = versionOf(stack, named.id, true)
      const made = await backend().store.split(boardId, stack.id, version.id)
      context.record({ kind: 'split', label: `Split "${version.label}" out of ${stack.name}`, status: 'done', detail: null, imageId: null, targetId: boardId })
      return { output: { stack: made.id, name: made.name } }
    }),
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'delete_images',
    description: describe('delete_images'),
    input: v.strictObject({ stacks: stacksInput }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { store, jobs } = backend()
      const summaries = await store.stacks(boardId)
      for (const raw of data.stacks) {
        if (SELECTORS[raw.trim().toLowerCase()] || summaries.some((summary) => summary.id === raw.trim())) continue
        const found = await locate(raw)
        if (found.version) throw new Error(`${raw.trim()} is a version of "${found.stack.name}", not a whole picture: discard removes versions; delete_images deletes whole pictures with all their versions.`)
      }
      const { ids, capped } = resolveStacks(data.stacks, summaries, edit.batchMax)
      if (!ids.length) return { output: 'No stack matches: nothing was deleted.' }
      // their work stops first, so nothing writes into a stack that is gone
      for (const id of ids) await jobs.cancel(boardId, { stackId: id })
      const removed = await store.deleteStacks(boardId, ids)
      context.record({ kind: 'delete', label: `Deleted ${wordsOf(removed, 'picture')}`, status: 'done', detail: capped ? `${capped} more left out (batch limit)` : null, imageId: null, targetId: boardId })
      return { output: { deleted: removed, ...(capped ? { capped: `${capped} matching stacks were left out: one call covers at most ${edit.batchMax}.` } : {}) } }
    }),
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'rename',
    description: describe('rename'),
    input: v.strictObject({ stack: stackRef, name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.nameChars)) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const stack = await stackOf(data.stack)
      const renamed = await backend().store.renameStack(boardId, stack.id, data.name)
      context.record({ kind: 'rename', label: `Renamed "${stack.name}" to "${renamed.name}"`, status: 'done', detail: null, imageId: null, targetId: boardId })
      return { output: { stack: renamed.id, name: renamed.name } }
    }),
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'queue',
    description: describe('queue'),
    input: v.strictObject({ wait: v.optional(v.pipe(v.number(), v.minValue(1))), stop: v.optional(v.boolean()) }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const { jobs } = backend()
      let stopped: number | null = null
      if (data.stop) stopped = await jobs.cancel(boardId)
      // the queue answers at once: the agent never holds its turn waiting on work (`wait` is still accepted from older docs, and ignored)
      const state = await jobs.state(boardId)
      const idle = !state.queued && !state.running.length
      context.record({ kind: 'queue', label: stopped !== null ? `Stopped ${wordsOf(stopped, 'job')}` : 'Looked at the queue', status: 'done', detail: null, imageId: null, targetId: boardId })
      return { output: {
        waiting: state.queued, failed: state.failed, idle,
        running: state.running.map((item) => ({
          stack: item.stackId, version: item.versionId, stage: item.job?.stage ?? null,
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

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'models',
    description: describe('models'),
    input: v.strictObject({}),
    run: ({ toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      const catalog = await catalogOf()
      const board = await backend().store.board(boardId)
      const limit = context.policies.images.listModels
      const entry = (option: ImageModelOption) => ({ name: option.name, title: option.title, family: option.familyLabel ?? option.family, trigger_words: option.triggerWords })
      context.record({ kind: 'research', label: 'Looked at the Qwen-Image models', status: 'done', detail: null, imageId: null })
      return { output: {
        models: catalog.models.slice(0, limit).map(entry),
        ...(catalog.models.length > limit ? { more_models: catalog.models.length - limit } : {}),
        loras: catalog.loras.slice(0, limit).map(entry),
        ...(catalog.loras.length > limit ? { more_loras: catalog.loras.length - limit } : {}),
        default_model: catalog.defaultModel,
        setup: board ? { model: board.setup.model || null, loras: board.setup.loras.length ? treeLabel(board.setup.loras) : 'none' } : null,
      } }
    }),
  }))

  useConfiguredTool(context, 'image-edit', defineTool({
    name: 'setup',
    description: describe('setup'),
    input: v.strictObject({
      model: v.optional(v.pipe(v.string(), v.maxLength(limits.pathChars))),
      loras: v.optional(v.array(v.strictObject({ name: v.pipe(v.string(), v.maxLength(limits.pathChars)), strength: v.number() }))),
    }),
    run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
      if (data.model === undefined && data.loras === undefined) return { output: { ok: false, error: 'Nothing to change: give model or loras.' } }
      if (data.loras !== undefined) {
        const refused = loraPolicyProblem(context.imageInference?.agent, 'setup\'s loras')
        if (refused) return { output: { ok: false, error: refused } }
      }
      const { store } = backend()
      const board = await store.board(boardId)
      if (!board) throw new Error('This board no longer exists.')
      const catalog = await catalogOf()
      let model = board.setup.model
      if (data.model !== undefined) {
        const wanted = data.model.trim()
        if (!wanted || wanted.toLowerCase() === 'default') model = ''
        else {
          const name = installedNamed(catalog.models, wanted)
          if (!name) throw new Error(`No installed Qwen-Image model named "${wanted}". The models tool lists the installed ones.`)
          model = name
        }
      }
      let loras: LoraStep[] = board.setup.loras
      if (data.loras !== undefined) {
        const bounds = limits.loraStrength
        const picks: LoraStep[] = []
        for (const item of data.loras) {
          if (item.strength < bounds.min || item.strength > bounds.max) throw new Error(`The LoRA strength of ${item.name} must be between ${bounds.min} and ${bounds.max}.`)
          const name = installedNamed(catalog.loras, item.name)
          if (!name) throw new Error(`No installed LoRA named "${item.name}" that fits Qwen-Image 2.1. The models tool lists the installed ones.`)
          if (picks.some((pick) => pick.kind === 'base' && pick.name === name)) throw new Error(`The LoRA ${name} is listed twice.`)
          picks.push({ kind: 'base', name, strength: item.strength })
        }
        loras = picks
      }
      const saved = await store.updateBoard(boardId, { setup: { ...board.setup, model, loras } })
      const words = editSetupWords(saved.setup, editInferenceConfig(saved.setup, await (await import('~/server/picture-setup/workspace')).workspacePictureLevels(EDIT_ENGINE)))
      context.record({ kind: 'setup', label: 'Set the board\'s model and LoRAs', status: 'done', detail: words, imageId: null, targetId: boardId })
      return { output: { ok: true, setup: words } }
    }),
  }))
}

export const imageEditToolset: Toolset = {
  id: 'image-edit',
  instructions: (context) => context.docs.render(DOC, 'Instructions', { images: context.images }),
  register,
}

import type { ImageModelOption } from '~/lib/image-inference/catalog'
import { uuidv7 } from '~/lib/ids'
import type { AgentServices } from '~/server/agents/services'
import { excerpt, type JsonValue } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { askVerdict, cropToMask, cropWithBox, maskBounds, verdictText, type CropBox, type Verdict } from '~/server/agents/judging'
import { decodePng } from '~/server/image-runs/thumbnail'
import { modelStudioBackend, type ForgeQueueState, type ForgeWork } from '../context'
import type {
  ComponentRef, Feature, ForgeRender, ForgeRenderTag, ForgeSession, ForgeStatus, RackLora, Signature, TraceHeader,
} from '../../contracts/types'
import { decodeTrace, moduleKey, type Trace } from '../../domain/trace'

/**
 * What the forge agent's tools and tasks share: the shelf (installed LoRAs with their hashes), the rack, queueing renders
 * and waiting for the queue, SAM 3 masks and traces, the judge (a render against the concept, a trait on a crop around its
 * mask), components as text and the racks of ablations.
 */

export const LORA_ENGINE = 'qwen-image'
const DOC = 'toolsets/lora-forge'
/** The margin a feature's crop keeps around its mask (a share of the mask's size), and the longest side of a crop. */
const CROP_MARGIN = 0.15
const CROP_EDGE = 768

export const backendOf = (context: { services: AgentServices }) => modelStudioBackend(context.services)

export async function sessionOf(context: ToolsetContext): Promise<ForgeSession> {
  const session = await backendOf(context).store.session(context.ownerId)
  if (!session) throw new Error('This session no longer exists.')
  return session
}

export const slug = (text: string) => text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'feature'
const round1 = (value: number) => Math.round(value * 10) / 10
export const mean = (values: readonly number[]) => values.length ? round1(values.reduce((sum, value) => sum + value, 0) / values.length) : 0

// ---- The shelf: installed Qwen-Image LoRAs with their hashes ----

export type ShelfEntry = { option: ImageModelOption; sha256: string | null; made: boolean }

/** What Weightroom's record says of a LoRA (its file hash, and whether it was forged in AIStudio), by record id. */
const records = new Map<string, { sha256: string | null; made: boolean }>()

/** Every installed LoRA of the engine with its hash; one that Weightroom has not hashed yet has none and cannot go on the rack. */
export async function shelf(context: { services: AgentServices; signal: AbortSignal }): Promise<ShelfEntry[]> {
  const catalog = await context.services.imageCatalog?.(LORA_ENGINE)
  if (!catalog) throw new Error('The model library could not be read.')
  if (catalog.error && !catalog.loras.length) throw new Error(`The model library could not be read: ${catalog.error}`)
  const client = context.services.modelStore ? await context.services.modelStore().catch(() => null) : null
  const missing = catalog.loras.filter((option) => !records.get(option.id)?.sha256)
  if (client) {
    for (let at = 0; at < missing.length; at += 6) {
      await Promise.all(missing.slice(at, at + 6).map(async (option) => {
        try {
          const { record } = await client.model(option.id, undefined, context.signal)
          const file = record.files.find((item) => item.role === 'model') ?? record.files[0]
          records.set(option.id, { sha256: file?.sha256 ?? null, made: record.origin.via === 'forge' })
        } catch (error) {
          context.signal.throwIfAborted()
          if (!records.has(option.id)) records.set(option.id, { sha256: null, made: false })
        }
      }))
    }
  }
  return catalog.loras.map((option) => ({ option, ...(records.get(option.id) ?? { sha256: null, made: false }) }))
}

const baseName = (name: string) => name.split('/').pop()!.toLowerCase().replace(/\.[a-z0-9]+$/, '')

/** The shelf LoRA a loader name, title or hash (8 letters or more) means; throws with why not. */
export function findLora(entries: readonly ShelfEntry[], text: string): ShelfEntry {
  const wanted = text.trim().toLowerCase()
  const exact = entries.find((entry) => entry.option.name.toLowerCase() === wanted)
    ?? entries.find((entry) => entry.option.title.toLowerCase() === wanted)
    ?? entries.find((entry) => entry.sha256 !== null && (entry.sha256 === wanted || (wanted.length >= 8 && entry.sha256.startsWith(wanted))))
    ?? entries.find((entry) => baseName(entry.option.name) === baseName(wanted))
  if (exact) return exact
  const partial = entries.filter((entry) => `${entry.option.title} ${entry.option.name}`.toLowerCase().includes(wanted))
  if (partial.length === 1) return partial[0]
  if (partial.length > 1) throw new Error(`"${text}" matches ${partial.length} LoRAs: ${partial.slice(0, 6).map((entry) => entry.option.title).join('; ')}. Name one exactly.`)
  throw new Error(`No installed Qwen-Image LoRA "${text}". shelf lists them.`)
}

/** A shelf LoRA as a rack entry at a strength. */
export function rackEntry(entry: ShelfEntry, strength: number): RackLora {
  if (!entry.sha256) throw new Error(`${entry.option.title} has no hash in the model library yet (Weightroom hashes a file when it is installed): it cannot be traced, so it cannot go on the rack.`)
  return { lora: entry.option.name, sha256: entry.sha256, name: entry.option.title, strength, muted: false, blocks: null, components: null }
}

export const bySha = (entries: readonly ShelfEntry[], sha256: string) => entries.find((entry) => entry.sha256 === sha256) ?? null

/** A rack as the agent reads it (and Bit's choreography finds the strips by `sha256`). */
export const rackOut = (rack: readonly RackLora[]): JsonValue[] => rack.map((lora) => ({
  lora: lora.name, sha256: lora.sha256, strength: lora.strength,
  ...(lora.muted ? { muted: true } : {}), ...(lora.blocks ? { blocks: true } : {}), ...(lora.components ? { components: true } : {}),
}))

/** The rack entry a text means: its hash (or 8+ letters of it), loader name or title, else a part of its name. */
export function findRackLora(rack: readonly RackLora[], text: string): RackLora | undefined {
  const wanted = text.trim().toLowerCase()
  if (!wanted) return undefined
  return rack.find((lora) => lora.sha256 === wanted || lora.lora.toLowerCase() === wanted || lora.name.toLowerCase() === wanted)
    ?? (wanted.length >= 8 ? rack.find((lora) => lora.sha256.startsWith(wanted)) : undefined)
    ?? rack.find((lora) => baseName(lora.lora) === baseName(wanted))
    ?? rack.find((lora) => `${lora.name} ${lora.lora}`.toLowerCase().includes(wanted))
}

/** The item of a list a reference means: its id, 8+ letters of its start or end, or `latest`/`last` for the newest (the list is oldest first). */
export function findById<T extends { id: string }>(items: readonly T[], ref: string): T | undefined {
  const wanted = ref.trim().toLowerCase()
  if (wanted === 'latest' || wanted === 'last') return items.at(-1)
  const exact = items.find((item) => item.id.toLowerCase() === wanted)
  if (exact) return exact
  if (wanted.length < 8) return undefined
  const partial = items.filter((item) => item.id.toLowerCase().startsWith(wanted) || item.id.toLowerCase().endsWith(wanted))
  return partial.length === 1 ? partial[0] : undefined
}

export const rackWords = (rack: readonly RackLora[]) => rack.filter((lora) => !lora.muted).map((lora) => `${lora.name} ${lora.strength}`).join(', ')

// ---- Queueing and waiting ----

const seedsOf = new WeakMap<object, number[]>()
const randomSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] % 2_147_483_647

/** The seeds of this request: the same for every call of one turn, so only the rack differs between its renders. */
export function turnSeeds(context: ToolsetContext, count: number): number[] {
  const known = seedsOf.get(context) ?? []
  while (known.length < count) known.push(randomSeed())
  seedsOf.set(context, known)
  return known.slice(0, count)
}

export const freshSeed = randomSeed

const queuedOf = new WeakMap<ToolsetContext, Map<string, string>>()

/**
 * The renders this request already queued, by rack and seed: the same rack at the same seed makes the same picture, so a
 * repeated render call (a model checking its own work) is answered with the ones it queued instead of queuing them again.
 */
export function queuedThisTurn(context: ToolsetContext): Map<string, string> {
  let known = queuedOf.get(context)
  if (!known) queuedOf.set(context, known = new Map())
  return known
}

export const renderKey = (rack: readonly RackLora[], seed: number) =>
  `${seed}|${rack.filter((lora) => !lora.muted && lora.strength !== 0).map((lora) => `${lora.sha256}@${lora.strength}:${lora.blocks?.join(',') ?? 'all'}:${JSON.stringify(lora.components)}`).join(';')}`

export type RenderItem = { rack: RackLora[]; seed: number; tags: ForgeRenderTag[]; prompt?: string; negative?: string; draft?: string; label?: string }

const labelOf = (rack: readonly RackLora[], seed: number) => `${rackWords(rack) || 'no LoRAs'} · seed ${seed}`

/** Queues renders of the session's concept; returns their ids in order. */
export async function queueRenders(context: ToolsetContext, session: ForgeSession, items: readonly RenderItem[]): Promise<string[]> {
  const labelChars = context.policies.validation.labelChars
  const work: ForgeWork[] = items.map((item) => ({
    id: uuidv7(),
    recipe: { prompt: item.prompt ?? session.concept.prompt, negative: item.negative ?? session.concept.negative, seed: item.seed, setup: session.setup, rack: item.rack, ...(item.draft ? { draft: item.draft } : {}) },
    label: excerpt(item.label ?? labelOf(item.rack, item.seed), labelChars), tags: [...item.tags],
  }))
  const queued = await backendOf(context).jobs.enqueue(session.id, work)
  return queued.map((item) => item.renderId)
}

/** Waits until the session's queue has nothing queued or running; stopping the turn stops the wait. */
export async function settle(context: ToolsetContext, chunkMs = 15_000): Promise<ForgeQueueState> {
  const { jobs } = backendOf(context)
  for (;;) {
    context.signal.throwIfAborted()
    const state = await jobs.idle(context.ownerId, chunkMs, context.signal)
    context.signal.throwIfAborted()
    if (!state.queued && !state.running.length) return state
  }
}

/** Stops the given renders (queued or running) if the turn is stopped before they finish. */
export function cancelOnAbort(context: ToolsetContext, renderIds: readonly string[]): void {
  const { jobs } = backendOf(context)
  context.signal.addEventListener('abort', () => { for (const renderId of renderIds) void jobs.cancel(context.ownerId, { renderId }).catch(() => {}) }, { once: true })
}

/** The renders as they stand now; ones that are gone are left out. */
export async function readRenders(context: ToolsetContext, ids: readonly string[]): Promise<ForgeRender[]> {
  const { store } = backendOf(context)
  const found = await Promise.all(ids.map((id) => store.render(context.ownerId, id)))
  return found.filter((render): render is ForgeRender => render !== null)
}

/** Queued renders finished: the complete ones, and why each of the others did not. */
export async function finishedRenders(context: ToolsetContext, ids: readonly string[]): Promise<{ complete: ForgeRender[]; failed: { render: string; error: string }[] }> {
  const renders = await readRenders(context, ids)
  return {
    complete: renders.filter((render) => render.status === 'complete'),
    failed: ids.filter((id) => !renders.some((render) => render.id === id && render.status === 'complete'))
      .map((id) => ({ render: id, error: renders.find((render) => render.id === id)?.error ?? 'it did not finish' })),
  }
}

export async function sha256Of(bytes: Uint8Array): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', bytes as BufferSource)
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, '0')).join('')
}

// ---- Features: masks and traces ----

/** The features of a render, found by id or name (a unique part of a name too). */
export function findFeature(render: ForgeRender, text: string): Feature {
  const wanted = text.trim().toLowerCase()
  const feature = render.features.find((item) => item.id.toLowerCase() === wanted) ?? render.features.find((item) => item.name.toLowerCase() === wanted)
  if (feature) return feature
  const partial = render.features.filter((item) => item.name.toLowerCase().includes(wanted))
  if (partial.length === 1) return partial[0]
  throw new Error(render.features.length
    ? `This render has no feature "${text}". Its features: ${render.features.map((item) => item.name).join(', ')}.`
    : 'This render has no features yet: dissect it first.')
}

/** Segments phrases on renders with SAM 3 and waits for the masks; says which phrases found something, by `renderId:featureId`. */
export async function segmentMany(context: ToolsetContext, work: readonly { renderId: string; features: readonly { id: string; phrase: string }[] }[]): Promise<Map<string, boolean>> {
  const { store } = backendOf(context)
  for (const item of work) await backendOf(context).jobs.segment(context.ownerId, item.renderId, item.features)
  await settle(context)
  const found = new Map<string, boolean>()
  for (const item of work) {
    for (const feature of item.features) {
      const mask = await store.readMask(context.ownerId, item.renderId, feature.id)
      const raster = mask ? decodePng(mask) : null
      found.set(`${item.renderId}:${feature.id}`, mask !== null && (raster ? maskBounds(raster) !== null : true))
    }
  }
  return found
}

/** Segments phrases on one render; says which of them found something, by feature id. */
export async function segmentFeatures(context: ToolsetContext, renderId: string, features: readonly { id: string; phrase: string }[]): Promise<Map<string, boolean>> {
  const found = await segmentMany(context, [{ renderId, features }])
  return new Map(features.map((feature) => [feature.id, found.get(`${renderId}:${feature.id}`) ?? false]))
}

/** Re-runs finished renders with the tracer and their feature masks, waits, and returns each one that has its trace recorded now. */
export async function traceRenders(context: ToolsetContext, renderIds: readonly string[]): Promise<ForgeRender[]> {
  for (const renderId of renderIds) await backendOf(context).jobs.trace(context.ownerId, renderId)
  await settle(context)
  return (await readRenders(context, renderIds)).filter((render) => render.trace !== null)
}

/** Re-runs a finished render with the tracer and its feature masks, waits, and returns the render with its trace recorded. */
export async function traceRender(context: ToolsetContext, renderId: string): Promise<ForgeRender> {
  const [render] = await traceRenders(context, [renderId])
  if (render) return render
  const problem = (await backendOf(context).jobs.state(context.ownerId)).problems.find((item) => item.renderId === renderId && item.kind === 'trace')
  throw new Error(problem ? `The trace failed: ${problem.error}` : 'The trace did not finish: the queue stopped without writing it.')
}

/** A traced render's trace, decoded. */
export async function readTrace(context: ToolsetContext, renderId: string): Promise<Trace> {
  const { store } = backendOf(context)
  const [header, bytes] = await Promise.all([store.readTraceHeader(context.ownerId, renderId), store.readTraceData(context.ownerId, renderId)])
  if (!header || !bytes) throw new Error('This render has no trace yet: trace it first.')
  return decodeTrace(header, bytes)
}

// ---- Components as text ----

/** `b22.attn.to_v#3`: block 22, module attn.to_v, component 3. */
export const componentText = (ref: ComponentRef) => `${ref.block === 'global' ? 'global' : `b${ref.block}`}.${ref.module}#${ref.k}`

const COMPONENT = /^(?:(.*):)?(b\d+|global)\.(.+)#(\d+)$/

/** A component written as text (`b22.to_v#3`, or `Neon Noir:b22.attn.to_v#3` to name its LoRA) as a reference into the trace's LoRAs and modules. */
export function resolveComponent(header: TraceHeader, text: string): ComponentRef {
  const match = COMPONENT.exec(text.trim())
  if (!match) throw new Error(`"${text}" is not a component: write b22.to_v#3 (block, module, component), with the LoRA before it as "name:b22.to_v#3" when the trace holds several.`)
  const [, loraText, blockText, moduleText, kText] = match
  const lora = loraText
    ? header.loras.find((item) => item.name.toLowerCase() === loraText.toLowerCase() || item.sha256 === loraText || (loraText.length >= 8 && item.sha256.startsWith(loraText)) || baseName(item.name) === baseName(loraText))
    : header.loras.length === 1 ? header.loras[0] : null
  if (!lora) throw new Error(loraText ? `The trace holds no LoRA "${loraText}".` : `Name the LoRA: "name:${text}". The trace holds ${header.loras.map((item) => item.name).join(', ')}.`)
  const block = blockText === 'global' ? 'global' : Number(blockText.slice(1))
  const modules = lora.modules.filter((item) => item.block === block)
  const module = modules.find((item) => item.name === moduleText) ?? (modules.filter((item) => item.name.endsWith(`.${moduleText}`)).length === 1 ? modules.find((item) => item.name.endsWith(`.${moduleText}`)) : undefined)
  if (!module) throw new Error(`${lora.name} has no module ${moduleText} in ${blockText}.`)
  const k = Number(kText)
  if (k >= module.rank) throw new Error(`${lora.name} ${blockText}.${module.name} has ${module.rank} components: ${k} is out of range.`)
  return { sha256: lora.sha256, block, module: module.name, k }
}

// ---- Ablation racks ----

const moduleKeysOf = (header: TraceHeader, sha256: string) => header.loras.find((item) => item.sha256 === sha256)?.modules.map((module) => ({ key: moduleKey(module.block, module.name), rank: module.rank })) ?? []

/** The rack with only the picked components on: each source LoRA of them, every module listed (a module not listed keeps all) with just its picked indices. */
export function keepOnlyRack(rack: readonly RackLora[], picked: readonly ComponentRef[], header: TraceHeader): RackLora[] {
  const out: RackLora[] = []
  for (const sha256 of new Set(picked.map((ref) => ref.sha256))) {
    const source = rack.find((lora) => lora.sha256 === sha256)
    if (!source) throw new Error('A picked component belongs to a LoRA that was not on the render\'s rack.')
    const components: Record<string, number[]> = {}
    for (const { key } of moduleKeysOf(header, sha256)) components[key] = []
    for (const ref of picked.filter((item) => item.sha256 === sha256)) (components[moduleKey(ref.block, ref.module)] ??= []).push(ref.k)
    for (const list of Object.values(components)) list.sort((a, b) => a - b)
    out.push({ ...source, muted: false, blocks: source.blocks, components })
  }
  return out
}

/** The rack as it was, with the picked components switched off (only the modules they sit in are listed). */
export function dropRack(rack: readonly RackLora[], picked: readonly ComponentRef[], header: TraceHeader): RackLora[] {
  return rack.map((lora) => {
    const mine = picked.filter((ref) => ref.sha256 === lora.sha256)
    if (!mine.length) return lora
    const ranks = new Map(moduleKeysOf(header, lora.sha256).map((item) => [item.key, item.rank]))
    const components: Record<string, number[]> = { ...(lora.components ?? {}) }
    for (const ref of mine) {
      const key = moduleKey(ref.block, ref.module)
      const base = components[key] ?? Array.from({ length: ranks.get(key) ?? 0 }, (_, index) => index)
      components[key] = base.filter((k) => k !== ref.k)
    }
    return { ...lora, components }
  })
}

// ---- The judge ----

const sizeText = (render: ForgeRender) => render.image ? `${render.image.width}×${render.image.height}` : ''

async function pictureOf(context: ToolsetContext, render: ForgeRender): Promise<Uint8Array> {
  const png = await backendOf(context).store.readImage(context.ownerId, render.id)
  if (!png) throw new Error('That render has no picture to judge.')
  return png
}

/** A render judged against a goal (the concept, or a rubric); nothing is stored. */
export async function rateWhole(context: ToolsetContext, render: ForgeRender, goal: string, label = 'Rating'): Promise<Verdict> {
  const session = await sessionOf(context)
  const values = {
    goal, focus: '', concept: session.concept.prompt, prompt: render.recipe.prompt, negative: render.recipe.negative, size: sizeText(render), rack: rackWords(render.recipe.rack),
  }
  return await askVerdict(context, {
    label, system: context.docs.render(DOC, 'Rate', values), prompt: context.docs.render(DOC, 'Rate request', values), png: await pictureOf(context, render),
  })
}

/** Stores a concept rating on a render: its score and the verdict in words. */
export async function recordConcept(context: ToolsetContext, renderId: string, verdict: Verdict): Promise<void> {
  await backendOf(context).store.updateRender(context.ownerId, renderId, (render) => ({ ...render, scores: { ...render.scores, concept: verdict.score }, verdict: verdictText(verdict) }))
}

export type Trait = { trait: string; rubric: string; phrase: string }

/** The picture a trait is judged on: the crop around its mask, or the whole render when it has no mask. */
export async function traitPicture(context: ToolsetContext, render: ForgeRender, maskId: string | null): Promise<{ png: Uint8Array; crop: boolean; box: CropBox | null }> {
  const { store } = backendOf(context)
  const picture = await pictureOf(context, render)
  const mask = maskId ? await store.readMask(context.ownerId, render.id, maskId) : null
  const cropped = mask ? cropToMask(picture, mask, { margin: CROP_MARGIN, edge: CROP_EDGE }) : null
  return cropped ? { png: cropped.png, crop: true, box: cropped.box } : { png: picture, crop: false, box: null }
}

/** The same region of another render (an ablation of this render), as a trait picture; the whole render when it cannot be cropped. */
export async function regionPicture(context: ToolsetContext, render: ForgeRender, box: CropBox | null): Promise<{ png: Uint8Array; crop: boolean }> {
  const picture = await pictureOf(context, render)
  const cropped = box ? cropWithBox(picture, box, CROP_EDGE) : null
  return cropped ? { png: cropped, crop: true } : { png: picture, crop: false }
}

/** One trait judged on a picture (a crop or a whole render); nothing is stored. */
export async function askTrait(context: ToolsetContext, render: ForgeRender, trait: Trait, picture: { png: Uint8Array; crop: boolean }, label = 'Rating a trait'): Promise<Verdict> {
  const values = { trait: trait.trait, rubric: trait.rubric, phrase: trait.phrase, size: sizeText(render), crop: picture.crop }
  return await askVerdict(context, { label, system: context.docs.render(DOC, 'Rate trait', values), prompt: context.docs.render(DOC, 'Rate trait request', values), png: picture.png })
}

// ---- The status card ----

export function statusWords(status: ForgeStatus | null): string | null {
  if (!status) return null
  const marks = { todo: '[ ]', doing: '[>]', done: '[x]', skipped: '[-]' } as const
  return `${status.goal}${status.steps.length ? `: ${status.steps.map((step, index) => `${index + 1}. ${marks[step.state]} ${step.text}`).join('; ')}` : ''}`
}

// ---- Signatures ----

/** What a signature found, kept per LoRA (by hash) as its fingerprint: the feature, the signature and how many components. */
export async function recordFingerprint(context: ToolsetContext, signature: Signature, names: ReadonlyMap<string, string>): Promise<void> {
  const { store } = backendOf(context)
  const bySource = new Map<string, Signature['components']>()
  for (const component of signature.components) bySource.set(component.ref.sha256, [...(bySource.get(component.ref.sha256) ?? []), component])
  for (const [sha256, components] of bySource) {
    await store.updateFingerprint(sha256, (current) => ({
      schemaVersion: 1, sha256, name: current?.name ?? names.get(sha256) ?? sha256,
      traits: [...(current?.traits ?? []).filter((trait) => trait.signature !== signature.id),
        { feature: signature.name, signature: signature.id, session: context.ownerId, components: components.length, score: round1(components.reduce((sum, item) => sum + item.evidence.score, 0)), at: Date.now() }],
      updatedAt: Date.now(),
    }))
  }
}

export const namesOf = (header: TraceHeader) => new Map(header.loras.map((lora) => [lora.sha256, lora.name]))

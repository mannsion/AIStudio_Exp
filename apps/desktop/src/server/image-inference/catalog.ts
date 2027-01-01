import type { ImageModelCatalog, ImageModelOption } from '../../lib/image-inference/catalog'
import { modelFormat, preferredModel } from '../../lib/image-inference/catalog'
import { engineRegistry, roleFits, type AudioEngine, type ImageEngine, type VideoEngine } from '../../lib/engines'
import { readCatalog } from '../catalog/store'
import { loadWorkflow } from '../comfy/workflows'
import { comfyStageRequirements, repositoryGatePaths } from '../models-gate/requirements'
import { modelPolicy, modelPolicyFor, type ModelPolicy } from '../models-policy/policy'
import { weightroom, type ModelPage, type Taxonomy, type WeightroomClient } from '../weightroom/client'
import { subscribe } from '../events/bus'
import { processSingleton } from '../process-singleton'
import type { ModelVariant } from '../image-runs/support'
import { listVirtualModels } from './virtual-models'
import { sizesFor } from '../../../../../infrastructure/weightroom/packages/core/src/sizes'
import { type ModelSampling, ownSamplingKeys, samplingFor, samplingKeys } from '../../../../../infrastructure/weightroom/packages/core/src/sampling'
import type { SourceRef } from '../../../../../infrastructure/weightroom/packages/core/src/types'

/**
 * An engine's catalog from weightroom: installed models, LoRAs (and VAEs, for
 * engines with a VAE override, plus whether their standard VAE is installed)
 * that fit the engine's target, one option per ComfyUI link in the folder its loader reads,
 * with family labels and lineage from weightroom's taxonomy. Weightroom being
 * down is reported in `error`, never thrown: the engine's workflow default
 * still runs.
 */
/** What a catalog reads of an engine: an image, video or audio engine (audio engines have no LoRAs). */
export type CatalogEngine = ImageEngine | VideoEngine | AudioEngine
const loraOf = (engine: CatalogEngine) => ('lora' in engine ? engine.lora : undefined)
const editWorkflowOf = (engine: CatalogEngine) => (engine.runtime === 'comfyui-image' ? engine.workflows.edit ?? null : null)
const vaeOf = (engine: CatalogEngine) => (engine.runtime === 'comfyui-image' ? engine.vae : undefined)
const textEncoderOf = (engine: CatalogEngine) => (engine.runtime === 'comfyui-image' ? engine.textEncoder : undefined)

export type CatalogDeps = {
  catalog: typeof readCatalog
  weightroom: () => WeightroomClient
  loadWorkflow: typeof loadWorkflow
  /** The first model of a stage of ComfyUI's manifest (an engine's standard VAE or model): its placement, title and pinned source ref. */
  standardModel?: (stage: string) => Promise<{ as: string; title: string; ref?: string | null } | null>
  /** The workspace's current NSFW policy for image models; defaults to reading the open workspace's setting. */
  policy?: typeof modelPolicy
  /** Keep the library's lists until weightroom reports a change (the app's own client); isolated clients always read. */
  cache?: boolean
}

async function manifestModel(stage: string) {
  const [first] = await comfyStageRequirements(repositoryGatePaths(), stage, 'image')
  return first ? { as: first.model, title: first.title, ref: first.ensure.ref } : null
}

const defaults: CatalogDeps = { weightroom, loadWorkflow, standardModel: manifestModel, catalog: readCatalog, policy: modelPolicy, cache: true }

// The workflow default and standard-VAE lookup only read repository files (the workflow
// definition, the ComfyUI model manifest); for one engine id they never change within a
// process, so read them once instead of per turn.
const staticCache = new Map<string, {
  key: string; fallback: Promise<string | null>; standard: Promise<{ name: string; title: string } | null>; steps: Promise<{ generate: number | null; edit: number | null }>
  sampling: Promise<ModelSampling | null>
}>()

async function staticEngineParts(engine: CatalogEngine, deps: CatalogDeps, modelStage: string | null) {
  const key = JSON.stringify({ workflow: engine.workflows.generate, edit: editWorkflowOf(engine), required: engine.model.required, vae: vaeOf(engine), hasStandardModel: Boolean(deps.standardModel), modelStage })
  const cached = staticCache.get(engine.id)
  // the default model is read again every time: a workflow file whose default changes takes effect without a restart
  if (cached?.key === key) return { ...cached, fallback: workflowDefault(engine, deps) }
  const steps = Promise.all([workflowSteps(engine.workflows.generate, deps), workflowSteps(editWorkflowOf(engine), deps)]).then(([generate, edit]) => ({ generate, edit }))
  const entry = { key, fallback: workflowDefault(engine, deps), standard: standardVae(engine, deps), steps, sampling: standardSampling(engine, deps, modelStage) }
  staticCache.set(engine.id, entry)
  return entry
}

// Models/LoRAs/VAEs/taxonomy come from weightroom; the library's are cached per engine until weightroom reports a change
// (`weightroom.changed` with models, relayed from its own event stream, which also reports one on every reconnect) or the
// bus resyncs, so a download, removal or reclassification shows at once and nothing is refetched every turn.
type WeightroomParts = { models: ModelPage; loras: ModelPage | null; vaes: ModelPage | null; textEncoders: ModelPage | null; taxonomy: Taxonomy }
const library = processSingleton('image-inference.catalog', () => ({ cache: new Map<string, Promise<WeightroomParts>>(), following: false, lastGood: new Map<string, WeightroomParts>() }))
// a process started before `lastGood` existed (a dev server kept running across the change) keeps its old singleton: add it
library.lastGood ??= new Map()

function followLibrary() {
  if (library.following) return
  library.following = true
  subscribe('global', undefined, (event) => {
    if (event.topic === 'resync' || (event.topic === 'weightroom.changed' && event.payload.models)) library.cache.clear()
  })
}

/** Read the library again on the next lookup (an agent just downloaded a model; the change event may still be on its way). */
export function refreshImageModelCatalogs() {
  library.cache.clear()
}

function readWeightroomParts(engine: CatalogEngine, client: WeightroomClient): Promise<WeightroomParts> {
  return Promise.all([
    client.models({ target: engine.target, kind: engine.model.kind, view: 'comfyui', sort: 'name' }),
    loraOf(engine) ? client.models({ target: engine.target, kind: loraOf(engine)!.kind, view: 'comfyui', sort: 'name' }) : null,
    vaeOf(engine) ? client.models({ target: engine.target, kind: vaeOf(engine)!.kind, view: 'comfyui', sort: 'name' }) : null,
    textEncoderOf(engine) ? client.models({ target: engine.target, kind: textEncoderOf(engine)!.kind, view: 'comfyui', sort: 'name' }) : null,
    client.taxonomy(),
  ]).then(([models, loras, vaes, textEncoders, taxonomy]) => ({ models, loras, vaes, textEncoders, taxonomy }))
}

/** The library's parts, through the cache when `cached`. A failed read is not kept. */
function weightroomEngineParts(engine: CatalogEngine, client: WeightroomClient, cached: boolean): Promise<WeightroomParts> {
  if (!cached) return readWeightroomParts(engine, client)
  followLibrary()
  const key = JSON.stringify([engine.id, engine.target, engine.model, loraOf(engine), vaeOf(engine), textEncoderOf(engine)])
  let parts = library.cache.get(key)
  if (!parts) {
    // a read that fails while an earlier one succeeded answers with that one: Weightroom being down never empties the lists
    // (the files are still on disk); the next lookup asks Weightroom again
    const read: Promise<WeightroomParts> = readWeightroomParts(engine, client).then((fresh) => { (library.lastGood ??= new Map()).set(key, fresh); return fresh }, (error) => {
      if (library.cache.get(key) === read) library.cache.delete(key)
      const known = library.lastGood?.get(key)
      if (known) return known
      throw error
    })
    parts = read
    library.cache.set(key, parts)
  }
  return parts
}

type Families = Map<string, { label: string; parent?: string }>

function lineage(families: Families, family: string | null): string[] {
  const chain: string[] = []
  for (let current = family; current && !chain.includes(current); current = families.get(current)?.parent ?? null) chain.push(current)
  return chain
}

/** A file or version name that says v-prediction (`vpred`, `v-pred`, `v-prediction`): a guess, never a record. */
const V_PREDICTION_NAME = /v[- ]?pred/i

/**
 * A checkpoint's prediction facts for its catalog option (`ImageModelOption`): Weightroom's record answers when it has a
 * `prediction` (`predictionKeys` says whether the header carries the keys, `zsnr` zero terminal SNR). Without one, a name that
 * says v-prediction is a guess, marked as one (`predictionFrom` 'name', nothing known about keys or zsnr). Nothing when neither says.
 */
/** The prediction fields a Weightroom record may carry; the record is read as it is, so they stay optional until its list form has them. */
type RecordPrediction = { prediction?: 'v' | 'eps' | null; zsnr?: boolean; predictionKeys?: boolean | null }

export function predictionFacts(record: object, names: readonly string[]): Pick<ImageModelOption, 'prediction' | 'zsnr' | 'predictionFrom' | 'predictionKeys'> {
  const own = record as RecordPrediction
  if (own.prediction === 'v' || own.prediction === 'eps') {
    return { prediction: own.prediction, zsnr: own.zsnr === true, predictionFrom: 'record', predictionKeys: own.predictionKeys ?? null }
  }
  return names.some((name) => V_PREDICTION_NAME.test(name)) ? { prediction: 'v', zsnr: false, predictionFrom: 'name', predictionKeys: null } : {}
}

/**
 * One option per link the engine's loader reads; civitai versions are shown, Hub commits are not. A converted copy
 * (`derivedFrom`) is never an option of its own: its source is chosen, and the engine loads the copy in its place.
 */
export function catalogOptions(page: ModelPage, folder: string, taxonomy: Pick<Taxonomy, 'families'>): ImageModelOption[] {
  const families: Families = new Map(taxonomy.families.map((family) => [family.id, { label: family.label, parent: family.parent }]))
  const converted = new Set(page.items.flatMap((model) => model.derivedFrom ? [model.derivedFrom.record] : []))
  return page.items.filter((model) => !model.derivedFrom).flatMap((model) => model.links
    .filter((link) => link.view === 'comfyui' && link.folder === folder)
    .map((link) => ({
      id: model.id,
      name: link.name,
      title: model.source === 'civitai' && model.version ? `${model.name} · ${model.version}` : model.name,
      family: model.family,
      familyLabel: model.family ? families.get(model.family)?.label ?? model.family : null,
      lineage: lineage(families, model.family),
      triggerWords: model.triggerWords ?? [],
      tags: model.tags ?? [],
      nsfw: model.nsfw,
      acquiredAt: model.createdAt,
      // what its page recommends (Weightroom's list: the model assistant, else its examples), so a picker starts a LoRA at its
      // strength and a place that adds it can say when its settings fight the run's
      negativePrompt: model.negativePrompt ?? null,
      strength: model.strength ?? null,
      recipeSteps: model.recipeSteps ?? null,
      warnings: model.warnings ?? [],
      format: modelFormat(model.precision, link.name.split('/').pop()!),
      converted: converted.has(model.id),
      ...predictionFacts(model, [model.name, model.version ?? '', link.name]),
    })))
}

/**
 * The converted copy, by a Weightroom variant recipe, of the installed model an engine loads by `name`: made (its loader
 * name in the engine's model folder), being made (the first ask starts it; its job's progress), or why not. Null when
 * the library has no model of the engine by that name, or the name is a copy already.
 */
export async function engineModelVariant(engine: CatalogEngine, name: string, recipe: string, deps: CatalogDeps = defaults, start = true): Promise<ModelVariant | null> {
  const client = deps.weightroom()
  const parts = await weightroomEngineParts(engine, client, deps.cache ?? false)
  const inFolder = (link: { view: string; folder: string }) => link.view === 'comfyui' && link.folder === engine.model.folder
  const model = parts.models.items.find((item) => item.links.some((link) => inFolder(link) && link.name === name))
  if (!model || model.derivedFrom) return null
  if (!start) {
    // Weightroom's variant call starts a conversion, so a look reads what exists instead: the copy beside its source, else the
    // conversion running for it. Nothing made and nothing running: an INT8 file runs as it is, any other is converted by its first run.
    const copy = parts.models.items.find((item) => item.derivedFrom?.record === model.id && item.derivedFrom.recipe === recipe)
    const copied = copy?.links.find(inFolder)
    if (copied) return { state: 'present', name: copied.name }
    const running = (await client.jobs({ type: 'convert', state: ['queued', 'running', 'paused'] })).find((job) => job.params.id === model.id && job.params.recipe === recipe)
    if (running) return { state: 'converting', title: model.name, format: recipe, progress: running.progress.bytesTotal ? { value: running.progress.bytesDone, max: running.progress.bytesTotal } : null }
    if (modelFormat(model.precision, name.split('/').pop()!) === 'int8') return { state: 'unsupported', reason: 'it is INT8 already' }
    return { state: 'converting', title: model.name, format: recipe, progress: null }
  }
  const answer = await client.variant(model.id, recipe)
  if (answer.state === 'unsupported') return answer
  if (answer.state === 'converting') {
    const { bytesDone, bytesTotal } = answer.job.progress
    return { state: 'converting', title: model.name, format: answer.format, progress: bytesTotal ? { value: bytesDone, max: bytesTotal } : null }
  }
  const link = answer.record.links.find(inFolder)
  return link ? { state: 'present', name: link.name } : { state: 'unsupported', reason: `its copy has no link in ComfyUI's ${engine.model.folder} folder` }
}

/** The model the engine's generate workflow loads when none is passed, or null when it needs one. */
async function workflowDefault(engine: CatalogEngine, deps: CatalogDeps): Promise<string | null> {
  if (engine.model.required) return null
  const definition = await deps.loadWorkflow(engine.workflows.generate).catch(() => null)
  const value = definition?.parameters.model?.default
  return typeof value === 'string' && value ? value : null
}

/** The steps a workflow declares as its default (the engine's own count), or null when it declares none. */
async function workflowSteps(workflow: string | null, deps: CatalogDeps): Promise<number | null> {
  if (!workflow) return null
  const definition = await deps.loadWorkflow(workflow).catch(() => null)
  const value = definition?.parameters.steps?.default
  return typeof value === 'number' && Number.isInteger(value) && value > 0 ? value : null
}

/** The engine's standard VAE as a name in its VAE folder (models.json places it as `<folder>/<name>`). */
async function standardVae(engine: CatalogEngine, deps: CatalogDeps): Promise<{ name: string; title: string } | null> {
  const vae = vaeOf(engine)
  if (!vae || !deps.standardModel) return null
  const model = await deps.standardModel(vae.standardStage).catch(() => null)
  const prefix = `${vae.folder}/`
  return model?.as.startsWith(prefix) ? { name: model.as.slice(prefix.length), title: model.title } : null
}

/**
 * The sizes of an engine's standard model before it is installed: its family's (the engine's `preferredFamily`) in Weightroom's
 * size table, what Weightroom answers for the file once it is in; null when the table has none for the family.
 */
/** The sizes of an engine's own family (Weightroom's table): what a model with no sizes of its own falls back to. */
export function standardSizes(engine: CatalogEngine) {
  const family = 'preferredFamily' in engine ? engine.preferredFamily ?? null : null
  return family ? sizesFor({ claims: [], baseModels: [], family }) : null
}

/** The source a manifest ref names (`hf:<repo>@<commit>:<path>`), the way Weightroom records it once the file is in. */
function sourceOf(ref: string): SourceRef | null {
  const match = /^hf:([^@:]+)@([^:]+):(.+)$/.exec(ref)
  return match ? { type: 'hf', repo: match[1], commit: match[2], paths: [match[3]] } : null
}

/**
 * The sampling of an engine's standard model before it is installed: Weightroom's table by the file's own Hub keys (the manifest pins
 * the file) and its family, what the record gets once the file is in; null when the table has none. A workflow that declares `sigmas`
 * needs it to plan the first run, which then fetches the file.
 */
async function standardSampling(engine: CatalogEngine, deps: CatalogDeps, modelStage: string | null): Promise<ModelSampling | null> {
  const model = modelStage && deps.standardModel ? await deps.standardModel(modelStage).catch(() => null) : null
  const source = model?.ref ? sourceOf(model.ref) : null
  const family = 'preferredFamily' in engine ? engine.preferredFamily ?? null : null
  if (!source && !family) return null
  return samplingFor({ ownKeys: source ? ownSamplingKeys(source) : [], baseModels: source ? samplingKeys({ source }) : [], family })
}

/** Does a file name carry `token` (case-insensitive) between non-alphanumerics or the name's ends: "4b" is in "qwen3vl_4b_bf16", not in "qwen3vl_14b". */
function hasNameToken(name: string, token: string): boolean {
  const file = name.split('/').pop() ?? name
  const escaped = token.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return new RegExp(`(^|[^a-z0-9])${escaped}($|[^a-z0-9])`, 'i').test(file)
}

/** Splits options into those the workspace's NSFW policy allows and those it hides. */
function partition(options: ImageModelOption[], policy: ModelPolicy) {
  return { allowed: options.filter((option) => policy.allowed(option)), blocked: options.filter((option) => !policy.allowed(option)) }
}

/**
 * Only models/LoRAs/VAEs the workspace's NSFW policy allows are listed (src/lib/models-policy/policy.ts);
 * the rest are reported in `blocked` so a saved choice of one resolves invalid instead of missing.
 */
export async function imageModelCatalog(engineId: string, deps: CatalogDeps = defaults): Promise<ImageModelCatalog> {
  return engineModelCatalog(engineId, deps)
}

/**
 * The same for any engine, image, video or audio (MiniMax H3: its checkpoints and LoRAs; Music 3: its checkpoints): installed models and LoRAs with the
 * NSFW policy applied, and the default model from the engine's generate workflow.
 */
export async function engineModelCatalog(engineId: string, deps: CatalogDeps = defaults): Promise<ImageModelCatalog> {
  const registry = engineRegistry(await deps.catalog())
  const runtime = registry.get(engineId)?.runtime
  const engine: CatalogEngine = runtime === 'comfyui-video' ? registry.videoDeclaration(engineId) : runtime === 'comfyui-audio' ? registry.audioDeclaration(engineId) : registry.imageEngine(engineId)
  // Only what the engine's roles run: Weightroom's scope is every engine's together, its targets are broader than one engine.
  const fitting = (options: ImageModelOption[], role: string) => {
    const declared = registry.role(engine.id, role)
    return declared ? options.filter((option) => roleFits(declared, option.lineage)) : options
  }
  // Custom deps without a policy (isolated fixtures) list everything; the defaults read the open workspace.
  const policy = deps.policy ? await deps.policy() : modelPolicyFor({ nsfw: true })
  const staticParts = await staticEngineParts(engine, deps, registry.role(engine.id, 'model')?.standardStage ?? null)
  const [fallback, standard, steps, sampling] = await Promise.all([staticParts.fallback, staticParts.standard, staticParts.steps, staticParts.sampling])
  try {
    const client = deps.weightroom()
    const { models, loras, vaes, textEncoders, taxonomy } = await weightroomEngineParts(engine, client, deps.cache === true)
    const modelParts = partition(fitting(catalogOptions(models, engine.model.folder, taxonomy), 'model'), policy)
    const loraParts = partition(loras && loraOf(engine) ? fitting(catalogOptions(loras, loraOf(engine)!.folder, taxonomy), 'lora') : [], policy)
    const engineVae = vaeOf(engine)
    const vaeParts = partition(vaes && engineVae ? fitting(catalogOptions(vaes, engineVae.folder, taxonomy), 'vae') : [], policy)
    const engineTextEncoder = textEncoderOf(engine)
    const textEncoderParts = partition(textEncoders && engineTextEncoder ? fitting(catalogOptions(textEncoders, engineTextEncoder.folder, taxonomy), 'text-encoder').filter((option) => !engineTextEncoder.nameHint || hasNameToken(option.name, engineTextEncoder.nameHint)) : [], policy)
    const installedOptions = modelParts.allowed
    // Models a plugin provides without a file (Merge Exp candidates in the merge engine's RAM) follow the installed ones, under the same NSFW policy
    const virtual = engine.runtime === 'comfyui-image'
      ? partition((await listVirtualModels(engine.id)).map((option) => ({ ...option, title: option.title.startsWith('Merge Exp') ? option.title : `Merge Exp · ${option.title}` })), policy)
      : { allowed: [], blocked: [] }
    const modelOptions = [...installedOptions, ...virtual.allowed]
    const vaeOptions = vaeParts.allowed
    const standardInstalled = fallback !== null && installedOptions.some((option) => option.name === fallback)
    return {
      engine: engine.id, models: modelOptions, loras: loraParts.allowed, vaes: vaeOptions, textEncoders: textEncoderParts.allowed,
      standardVae: standard ? { ...standard, installed: vaeOptions.some((option) => option.name === standard.name) } : null,
      // The workflow's own model when it is installed and allowed, else an installed one; it stays named (and so
      // resolves missing or hidden) only when nothing installed can stand in.
      // an engine with a pinned standard model runs it and the run fetches it; another installed file never stands in for it
      defaultModel: standardInstalled || registry.role(engine.id, 'model')?.standardStage ? fallback : preferredModel({ preferredFamily: 'preferredFamily' in engine ? engine.preferredFamily ?? null : null }, installedOptions) ?? fallback, error: null,
      // its family's sizes and its table sampling stand in until it is installed, so a session's first run on the engine can plan itself and then fetch it
      standardModel: fallback ? { name: fallback, installed: standardInstalled, ...(standardInstalled ? {} : { sizes: standardSizes(engine), sampling }) } : null,
      defaultSteps: steps.generate, editSteps: steps.edit,
      blocked: [...modelParts.blocked, ...virtual.blocked, ...loraParts.blocked, ...vaeParts.blocked, ...textEncoderParts.blocked],
    }
  } catch (error) {
    return {
      engine: engine.id, models: [], loras: [], vaes: [], textEncoders: [], standardVae: standard ? { ...standard, installed: false } : null,
      defaultModel: fallback, standardModel: fallback ? { name: fallback, installed: false, sizes: standardSizes(engine), sampling } : null, defaultSteps: steps.generate, editSteps: steps.edit,
      error: error instanceof Error ? error.message : String(error),
    }
  }
}

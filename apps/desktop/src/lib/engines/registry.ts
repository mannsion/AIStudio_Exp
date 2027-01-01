import * as v from 'valibot'
import { checkEngineDeclaration, engineDeclarationSchema } from './schema'
import type { AudioEngine, ComfyAudioEngine, ComfyImageEngine, ComfyVideoEngine, Engine, EngineModelRole, ImageEngine, SoundEngine, VideoEngine, VisionEngine } from './types'

/** Some kinds in some families (`is` exactly, `within` with descendants), optionally only some formats/sources: one engine role, without its fit. */
export type EngineModelRule = { kinds: string[]; families: ({ is: string } | { within: string })[]; formats?: string[]; sources?: string[] }

const familyKey = (family: { is: string } | { within: string }) => ('is' in family ? `is:${family.is}` : `within:${family.within}`)
// Locale-independent, so every process orders rules (and so Weightroom revisions) the same way.
const byCodeUnit = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0)

export type EngineDeclaration = v.InferOutput<typeof engineDeclarationSchema>

/**
 * The roles a video engine's `control` and `embeddings` declarations imply: the Fun ControlNet patch (Weightroom kind
 * `model-patch`, ComfyUI's `model_patches`) and the style embeddings (kind `embedding`, `embeddings`), in the engine's own
 * model family, unless the engine declares a role of that name itself. Image engines have none.
 */
function impliedRoles(engine: Engine): EngineModelRole[] {
  if (engine.runtime !== 'comfyui-video') return []
  const family = engine.roles.find((role) => role.role === 'model')?.families[0]
  if (!family) return []
  const families: EngineModelRole['families'] = ['is' in family ? { is: family.is, fit: 'native' } : { within: family.within, fit: 'native' }]
  const declared = new Set(engine.roles.map((role) => role.role))
  return [
    ...(engine.control && !declared.has('control') ? [{ role: 'control', label: 'Control patch', kinds: ['model-patch'], families, formats: ['safetensors'], folder: 'model_patches' }] : []),
    ...(engine.embeddings && !declared.has('embedding') ? [{ role: 'embedding', label: 'Embedding', kinds: ['embedding'], families, folder: 'embeddings' }] : []),
  ]
}

function roleOf(engine: Engine, name: string): EngineModelRole | null {
  return engine.roles.find((role) => role.role === name) ?? impliedRoles(engine).find((role) => role.role === name) ?? null
}

/** Does a model of this family lineage (most specific first; empty when unknown) fit the role: `is` its own family, `within` anywhere in its lineage. Unknown families fit. */
export function roleFits(role: Pick<EngineModelRole, 'families'>, lineage: readonly string[]): boolean {
  if (!lineage.length) return true
  return role.families.some((family) => ('is' in family ? lineage[0] === family.is : lineage.includes(family.within)))
}

function withAccessors(engine: ComfyImageEngine): ImageEngine {
  const model = roleOf(engine, 'model')
  const lora = roleOf(engine, 'lora')
  const vae = roleOf(engine, 'vae')
  const textEncoder = engine.roles.find((role) => role.role === 'text-encoder')
  if (!model || !lora) throw new Error(`Image engine ${engine.id} is missing its 'model' or 'lora' role.`)
  return {
    ...engine,
    model: { kind: model.kinds[0], folder: model.folder ?? '', label: model.label, required: model.required ?? false },
    lora: { kind: lora.kinds[0], folder: lora.folder ?? '' },
    ...(vae ? { vae: { kind: vae.kinds[0], folder: vae.folder ?? '', standardStage: vae.standardStage ?? '' } } : {}),
    ...(textEncoder ? { textEncoder: { kind: textEncoder.kinds[0], folder: textEncoder.folder ?? '', ...(textEncoder.nameHint ? { nameHint: textEncoder.nameHint } : {}), offers: textEncoder.offers ?? [] } } : {}),
    ...(engine.support || vae?.standardStage ? { supportStage: engine.support ?? vae!.standardStage! } : {}),
  }
}

function withVideoAccessors(engine: ComfyVideoEngine): VideoEngine {
  const model = roleOf(engine, 'model')
  const lora = roleOf(engine, 'lora')
  if (!model || !lora) throw new Error(`Video engine ${engine.id} is missing its 'model' or 'lora' role.`)
  return {
    ...engine,
    model: { kind: model.kinds[0], folder: model.folder ?? '', label: model.label, required: model.required ?? false },
    lora: { kind: lora.kinds[0], folder: lora.folder ?? '' },
    supportStage: engine.support,
    ...(model.standardStage ? { modelStage: model.standardStage } : {}),
  }
}

function withAudioAccessors(engine: ComfyAudioEngine): AudioEngine {
  const model = roleOf(engine, 'model')
  if (!model) throw new Error(`Audio engine ${engine.id} is missing its 'model' role.`)
  return {
    ...engine,
    model: { kind: model.kinds[0], folder: model.folder ?? '', label: model.label, required: model.required ?? false },
    supportStage: engine.support,
    ...(model.standardStage ? { modelStage: model.standardStage } : {}),
  }
}

export type EngineRegistry = {
  readonly all: readonly Engine[]
  readonly image: readonly ImageEngine[]
  get(id: string): Engine | null
  readonly video: readonly VideoEngine[]
  readonly audio: readonly AudioEngine[]
  /** Local sound/TTS engines running on Conductor's `engine` lane with Weightroom models (e.g. Qwen3-TTS). */
  readonly sound: readonly SoundEngine[]
  /** Vision engines (YOLO + DWPose), apart from `all`: they have no models for Weightroom and no workflows. */
  readonly vision: readonly VisionEngine[]
  imageEngine(id: string): ImageEngine
  /** A video engine by id (not `videoEngine`, which server/video/engine.ts owns). */
  videoDeclaration(id: string): VideoEngine
  /** An audio engine by id (MiniMax Music 3). */
  audioDeclaration(id: string): AudioEngine
  /** A sound/TTS engine by id (Qwen3-TTS). */
  soundEngine(id: string): SoundEngine
  /** The image engine that owns the workflow; video and audio workflows belong to no image engine. */
  forWorkflow(workflow: string): ImageEngine | null
  keepsFrame(workflow: string): boolean
  /** Whether the workflow is an engine's control workflow (generate or edit with ControlNet). */
  isControlWorkflow(workflow: string): boolean
  role(engineId: string, role: string): EngineModelRole | null
  /** One rule per engine role (its kinds in its families, formats and sources), deduplicated and sorted: what the app can use, for Weightroom's scope. */
  modelRules(): EngineModelRule[]
}

export function createEngineRegistry(input: { core: readonly EngineDeclaration[]; plugins: readonly { plugin: string; engines: readonly EngineDeclaration[] }[] }): EngineRegistry {
  const declared: { declaration: EngineDeclaration; origin: string }[] = [
    ...input.core.map((declaration) => ({ declaration, origin: 'core' })),
    ...input.plugins.flatMap((entry) => entry.engines.map((declaration) => ({ declaration, origin: entry.plugin }))),
  ]

  const byId = new Map<string, string>() // engine id -> origin, for duplicate error messages
  const engines: Engine[] = []
  const vision: VisionEngine[] = []
  for (const { declaration, origin } of declared) {
    checkEngineDeclaration(declaration)
    const existingOrigin = byId.get(declaration.id)
    if (existingOrigin) throw new Error(`Duplicate engine id "${declaration.id}" (${existingOrigin} and ${origin}).`)
    byId.set(declaration.id, origin)
    if (declaration.runtime === 'vision') {
      vision.push({ ...declaration, origin })
      continue
    }
    engines.push({ ...declaration, origin } as Engine)
  }
  engines.sort((a, b) => a.id.localeCompare(b.id))
  vision.sort((a, b) => a.id.localeCompare(b.id))

  const workflowOwners = new Map<string, string>()
  for (const engine of engines) {
    if (engine.runtime === 'engine-sound') continue
    if (engine.runtime === 'comfyui-audio') {
      const existing = workflowOwners.get(engine.workflows.generate)
      if (existing) throw new Error(`Duplicate workflow id "${engine.workflows.generate}" (engines "${existing}" and "${engine.id}").`)
      workflowOwners.set(engine.workflows.generate, engine.id)
      continue
    }
    if (engine.runtime === 'comfyui-video') {
      for (const workflow of [engine.workflows.generate, engine.workflows.frames]) {
        if (!workflow) continue
        const existing = workflowOwners.get(workflow)
        if (existing) throw new Error(`Duplicate workflow id "${workflow}" (engines "${existing}" and "${engine.id}").`)
        workflowOwners.set(workflow, engine.id)
      }
      continue
    }
    for (const workflow of [engine.workflows.generate, engine.workflows.keyframe, engine.workflows.edit, engine.workflows.enhance, engine.editing.mode === 'instruction' ? engine.editing.keepFrameWorkflow : null, engine.editing.mode === 'instruction' ? engine.editing.maskWorkflow : null, engine.control?.workflow, engine.control?.editWorkflow, engine.detail?.workflow]) {
      if (!workflow) continue
      const existing = workflowOwners.get(workflow)
      if (existing) throw new Error(`Duplicate workflow id "${workflow}" (engines "${existing}" and "${engine.id}").`)
      workflowOwners.set(workflow, engine.id)
    }
  }

  const image = engines.filter((engine): engine is ComfyImageEngine => engine.runtime === 'comfyui-image').map(withAccessors)

  const video = engines.filter((engine): engine is ComfyVideoEngine => engine.runtime === 'comfyui-video').map(withVideoAccessors)

  const audio = engines.filter((engine): engine is ComfyAudioEngine => engine.runtime === 'comfyui-audio').map(withAudioAccessors)

  const sound = engines.filter((engine): engine is SoundEngine => engine.runtime === 'engine-sound')

  return {
    all: engines,
    image,
    video,
    audio,
    sound,
    vision,
    soundEngine(id) {
      const engine = sound.find((candidate) => candidate.id === id)
      if (!engine) throw new Error(`Unknown sound engine "${id}".`)
      return engine
    },
    audioDeclaration(id) {
      const engine = audio.find((candidate) => candidate.id === id)
      if (!engine) throw new Error(`Unknown audio engine "${id}".`)
      return engine
    },
    videoDeclaration(id) {
      const engine = video.find((candidate) => candidate.id === id)
      if (!engine) throw new Error(`Unknown video engine "${id}".`)
      return engine
    },
    get(id) {
      return engines.find((engine) => engine.id === id) ?? null
    },
    imageEngine(id) {
      const engine = image.find((candidate) => candidate.id === id)
      if (!engine) throw new Error(`Unknown image engine "${id}".`)
      return engine
    },
    forWorkflow(workflow) {
      return image.find((engine) =>
        engine.workflows.generate === workflow || engine.workflows.keyframe === workflow || engine.workflows.edit === workflow || engine.workflows.enhance === workflow
        || (engine.editing.mode === 'instruction' && (engine.editing.keepFrameWorkflow === workflow || engine.editing.maskWorkflow === workflow))
        || engine.control?.workflow === workflow || engine.control?.editWorkflow === workflow || (engine.id === 'krea2' && workflow === 'krea2-pose') || engine.detail?.workflow === workflow) ?? null
    },
    keepsFrame(workflow) {
      return image.some((engine) => engine.editing.mode === 'instruction' && engine.editing.keepFrameWorkflow === workflow)
    },
    isControlWorkflow(workflow) {
      return image.some((engine) => engine.control?.workflow === workflow || engine.control?.editWorkflow === workflow || (engine.id === 'krea2' && workflow === 'krea2-pose'))
    },
    role(engineId, role) {
      const engine = engines.find((candidate) => candidate.id === engineId)
      return engine ? roleOf(engine, role) : null
    },
    modelRules() {
      const rules = new Map<string, EngineModelRule>()
      for (const engine of engines) {
        for (const role of [...engine.roles, ...impliedRoles(engine)]) {
          const rule: EngineModelRule = {
            kinds: [...new Set(role.kinds)].sort(),
            families: role.families
              .map((family) => ('is' in family ? { is: family.is } : { within: family.within }))
              .sort((a, b) => byCodeUnit(familyKey(a), familyKey(b))),
            ...(role.formats?.length ? { formats: [...new Set(role.formats)].sort() } : {}),
            ...(role.sources?.length ? { sources: [...new Set(role.sources)].sort() } : {}),
          }
          rules.set(JSON.stringify(rule), rule)
        }
      }
      return [...rules.entries()].sort(([a], [b]) => byCodeUnit(a, b)).map(([, rule]) => rule)
    },
  }
}

/** The vision engine the app runs: the first core one (else the first of any origin), or null when none is declared. */
export function activeVisionEngine(registry: Pick<EngineRegistry, 'vision'>): VisionEngine | null {
  return registry.vision.find((engine) => engine.origin === 'core') ?? registry.vision[0] ?? null
}

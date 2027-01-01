import type { JsonValue } from '~/lib/json'
import type { ImageEngine } from '~/lib/engines/types'
import type { PictureSetupValues, SetupFieldId } from './types'

/**
 * The fields of a picture setup as data: what each is, how it is shown and edited (`kind`, `group`), and how it inherits. A field
 * that is `engineBound` belongs to the engine it was chosen for: a level that picks another engine starts it over, so a model,
 * its LoRAs or a pass never cross into an engine that cannot run them. `appliesTo` hides a field an engine has no use for (the
 * VAE on an engine without a VAE role). Later fields: add one here (a value of the setup) or declare a workflow parameter
 * (`registerSetupParams`), and every editor, resolver and agent guide picks it up.
 */

export type SetupFieldKind = 'engine' | 'preset' | 'model' | 'lora-tree' | 'vae' | 'text-encoder' | 'number' | 'refine' | 'face' | 'size' | 'edit' | 'choice' | 'text' | 'params' | 'sampler' | 'scheduler'
export type SetupFieldGroup = 'generate' | 'sampling' | 'passes' | 'edit' | 'agent' | 'advanced'

/** ComfyUI's sampler names (KSampler `sampler_name`), as the setup editor offers them. */
export const COMFY_SAMPLERS: readonly string[] = [
  'euler', 'euler_ancestral', 'heun', 'dpm_2', 'dpm_2_ancestral', 'lms', 'dpm_fast', 'dpm_adaptive', 'dpmpp_2s_ancestral', 'dpmpp_sde', 'dpmpp_2m', 'dpmpp_2m_sde',
  'dpmpp_3m_sde', 'ddpm', 'lcm', 'ipndm', 'deis', 'res_multistep', 'gradient_estimation', 'er_sde', 'seeds_2', 'seeds_3', 'sa_solver', 'uni_pc', 'ddim',
]
/**
 * Every sampler name ComfyUI's KSampler accepts (comfy/samplers.py SAMPLER_NAMES at the pinned commit): a recipe's sampler outside
 * it is never sent (recipe.ts). The editor offers the shorter list above.
 */
export const COMFY_SAMPLER_NAMES: ReadonlySet<string> = new Set([
  'euler', 'euler_cfg_pp', 'euler_ancestral', 'euler_ancestral_cfg_pp', 'heun', 'heunpp2', 'exp_heun_2_x0', 'exp_heun_2_x0_sde', 'dpm_2', 'dpm_2_ancestral',
  'lms', 'dpm_fast', 'dpm_adaptive', 'dpmpp_2s_ancestral', 'dpmpp_2s_ancestral_cfg_pp', 'dpmpp_sde', 'dpmpp_sde_gpu', 'dpmpp_2m', 'dpmpp_2m_cfg_pp',
  'dpmpp_2m_sde', 'dpmpp_2m_sde_gpu', 'dpmpp_2m_sde_heun', 'dpmpp_2m_sde_heun_gpu', 'dpmpp_3m_sde', 'dpmpp_3m_sde_gpu', 'ddpm', 'lcm', 'ipndm', 'ipndm_v',
  'deis', 'cfgpp_ud10_ab', 'res_multistep', 'res_multistep_cfg_pp', 'res_multistep_ancestral', 'res_multistep_ancestral_cfg_pp', 'gradient_estimation',
  'gradient_estimation_cfg_pp', 'er_sde', 'seeds_2', 'seeds_3', 'sa_solver', 'sa_solver_pece', 'ddim', 'uni_pc', 'uni_pc_bh2',
])
/** ComfyUI's scheduler names (KSampler `scheduler`). */
export const COMFY_SCHEDULERS: readonly string[] = ['simple', 'normal', 'karras', 'exponential', 'sgm_uniform', 'beta', 'linear_quadratic', 'kl_optimal', 'ddim_uniform']

/** What an engine can take, read from its declaration (`engineFacts`). */
export type EngineFacts = { id: string; vae: boolean; textEncoder: boolean; clipSkip: boolean; refine: boolean; face: boolean; workflows: readonly string[] }

export type SetupFieldDef = {
  id: SetupFieldId
  label: string
  /** one plain line: what it does */
  help: string
  kind: SetupFieldKind
  group: SetupFieldGroup
  engineBound: boolean
  /** a choice's options */
  options?: readonly { value: string; label: string; help?: string }[]
  appliesTo?: (engine: EngineFacts) => boolean
}

export const SETUP_FIELDS: readonly SetupFieldDef[] = [
  { id: 'engine', label: 'Engine', help: 'The image engine pictures are generated with.', kind: 'engine', group: 'generate', engineBound: false },
  { id: 'preset', label: 'Preset', help: 'How prompts are written for the engine (its line).', kind: 'preset', group: 'generate', engineBound: true },
  { id: 'model', label: 'Model', help: 'The checkpoint; empty is the line\'s default model.', kind: 'model', group: 'generate', engineBound: true },
  { id: 'loras', label: 'LoRAs', help: 'Applied in order to every generated picture.', kind: 'lora-tree', group: 'generate', engineBound: true },
  { id: 'vae', label: 'VAE', help: 'Decodes the picture: the standard one, the checkpoint\'s own, or another.', kind: 'vae', group: 'generate', engineBound: true, appliesTo: (engine) => engine.vae },
  { id: 'textEncoder', label: 'Text encoder', help: 'The model that reads the prompt. Standard: the engine\'s own.', kind: 'text-encoder', group: 'generate', engineBound: true, appliesTo: (engine) => engine.textEncoder },
  { id: 'steps', label: 'Steps', help: 'Empty runs the model\'s recipe, else the preset\'s, else the workflow\'s default.', kind: 'number', group: 'sampling', engineBound: true },
  { id: 'sampler', label: 'Sampler', help: 'Empty: the recipe\'s (the LoRA\'s or model\'s page), else the workflow\'s.', kind: 'sampler', group: 'sampling', engineBound: true },
  { id: 'scheduler', label: 'Scheduler', help: 'Empty: the recipe\'s (the LoRA\'s or model\'s page), else the workflow\'s. A scheduler set here replaces a recipe\'s exact step schedule.', kind: 'scheduler', group: 'sampling', engineBound: true },
  { id: 'cfg', label: 'CFG', help: 'Empty: the recipe\'s (the LoRA\'s or model\'s page), else the workflow\'s. Above 1 the negative prompt acts.', kind: 'number', group: 'sampling', engineBound: true },
  { id: 'negative', label: 'Negative prompt', help: 'Empty: the model\'s or LoRA\'s recommended negative, if any.', kind: 'text', group: 'sampling', engineBound: true },
  { id: 'clipSkip', label: 'Clip skip', help: 'Empty uses the preset\'s.', kind: 'number', group: 'sampling', engineBound: true, appliesTo: (engine) => engine.clipSkip },
  { id: 'size', label: 'Size', help: 'What a run asking for no size draws at; empty is the model\'s own.', kind: 'size', group: 'sampling', engineBound: false },
  { id: 'refine', label: 'Second pass', help: 'Enlarges every picture and redraws it lightly for detail.', kind: 'refine', group: 'passes', engineBound: true, appliesTo: (engine) => engine.refine },
  { id: 'face', label: 'Face pass', help: 'Finds every face and redraws it at a size the model draws well.', kind: 'face', group: 'passes', engineBound: true, appliesTo: (engine) => engine.face },
  { id: 'edit', label: 'Edits', help: 'Edits run with the generation setup, or on an engine of their own.', kind: 'edit', group: 'edit', engineBound: false },
  {
    id: 'modelCard', label: 'Model card', help: 'How much of the model\'s page the agent reads before it prompts.', kind: 'choice', group: 'agent', engineBound: false,
    options: [{ value: 'full', label: 'All of it', help: 'Description, notes, every example prompt' }, { value: 'short', label: 'Short', help: 'Base model, trigger words, the gist' }, { value: 'off', label: 'None' }],
  },
  {
    id: 'loraCards', label: 'LoRA cards', help: 'How much of each LoRA\'s page the agent reads.', kind: 'choice', group: 'agent', engineBound: false,
    options: [{ value: 'full', label: 'All of it' }, { value: 'short', label: 'Short', help: 'Trigger words and the gist' }, { value: 'off', label: 'None' }],
  },
  {
    id: 'loraPolicy', label: 'LoRAs for the agent', help: 'Whether the agent may choose LoRAs, must keep the ones set, or runs without any.', kind: 'choice', group: 'agent', engineBound: false,
    options: [{ value: 'keep', label: 'Keep these', help: 'Uses the ones set, never changes them (the default)' }, { value: 'free', label: 'Its choice', help: 'Picks, adds and removes LoRAs as the request needs' }, { value: 'none', label: 'No LoRAs', help: 'Runs without LoRAs and is told nothing about them' }],
  },
  { id: 'cardPrompting', label: 'Prompting from the card', help: 'Your own words on how the agent prompts this model from its card; added after the card.', kind: 'text', group: 'agent', engineBound: false },
  { id: 'params', label: 'Workflow parameters', help: 'Inputs of the engine\'s ComfyUI workflows, each set on its own.', kind: 'params', group: 'advanced', engineBound: true },
]

/** The value of every field no level sets. */
export const SETUP_BUILT_IN: PictureSetupValues = {
  engine: 'qwen-image', preset: null, model: '', loras: [], vae: '', textEncoder: '', clipSkip: null, steps: null, sampler: null, scheduler: null, cfg: null, negative: null, size: null, refine: null, face: null,
  edit: { use: 'generation' }, modelCard: 'full', loraCards: 'full', cardPrompting: '', loraPolicy: 'keep', params: {},
}

export const setupField = (id: SetupFieldId): SetupFieldDef => SETUP_FIELDS.find((field) => field.id === id)!
export const ENGINE_BOUND: ReadonlySet<SetupFieldId> = new Set(SETUP_FIELDS.filter((field) => field.engineBound).map((field) => field.id))

/** What an engine can take, from its registry entry. */
export function engineFacts(engine: ImageEngine): EngineFacts {
  return {
    id: engine.id, vae: Boolean(engine.vae), textEncoder: Boolean(engine.textEncoder), clipSkip: Boolean(engine.clipSkip), refine: Boolean(engine.refine), face: Boolean(engine.face),
    workflows: Object.values(engine.workflows).filter((name): name is string => typeof name === 'string'),
  }
}

/** The fields an engine shows (those it has a use for), in order. */
export const fieldsFor = (engine: EngineFacts | null, fields: readonly SetupFieldDef[] = SETUP_FIELDS): SetupFieldDef[] =>
  fields.filter((field) => !engine || !field.appliesTo || field.appliesTo(engine))

// ---- Workflow parameters (later ComfyUI inputs) ---------------------------------------------------------------------------

/** A workflow parameter a setup may set: declared by the code that owns the workflow, inherited like any field. */
export type SetupParamDef = {
  /** the workflow parameter's name, as the workflow declares it */
  name: string
  label: string
  help: string
  kind: 'number' | 'text' | 'toggle' | 'choice'
  options?: readonly { value: string; label: string }[]
  min?: number
  max?: number
  step?: number
  /** the engines whose workflows take it */
  engines: readonly string[]
  default: JsonValue
}

const params = new Map<string, { owner: string; def: SetupParamDef }>()

/** Declares workflow parameters a setup may set (one owner's call replaces its earlier ones). */
export function registerSetupParams(owner: string, defs: readonly SetupParamDef[]): void {
  for (const [key, entry] of params) if (entry.owner === owner) params.delete(key)
  for (const def of defs) params.set(def.name, { owner, def })
}

/** The workflow parameters an engine takes. */
export const setupParamsFor = (engine: string | null): SetupParamDef[] =>
  [...params.values()].map((entry) => entry.def).filter((def) => !engine || def.engines.includes(engine))

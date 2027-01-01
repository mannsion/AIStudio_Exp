import type { Family, Kind, Reference, SourceId } from '../../../../../infrastructure/weightroom/packages/core/src/types'
import { parseReference } from '../../../../../infrastructure/weightroom/packages/core/src/references'
import { roleFits, type EngineModelRole, type EngineRegistry } from '~/lib/engines'
import { civitaiBaseModels, contentShows, lineageOf, roleFit, scoutContent, type ScoutContent } from '~/server/model-scout/rules'
import { ScoutRefusal } from '~/server/model-scout/refusal'

/**
 * The shared model scout's rules (src/server/scout/): which Weightroom families, kinds and roles a search covers for a family set
 * (MiniMax H3's files, or one image engine's), where a found file belongs, and how a pasted ref reads. Pure: the server reads
 * Weightroom's taxonomy and passes it in. The content rules (what the workspace's NSFW setting lets through) are the model
 * scout's (src/server/model-scout/rules.ts), re-exported so every caller reads one rule.
 */

export { civitaiBaseModels, contentShows, lineageOf, roleFit, scoutContent, ScoutRefusal, type ScoutContent }

/** A refusal that also names the call that would work (the agent's `{ ok: false, error, fix }`). */
export class ScoutProblem extends ScoutRefusal {
  constructor(message: string, readonly fix?: string) {
    super(message)
    this.name = 'ScoutProblem'
  }
}

/** MiniMax H3's engine id: the one video engine the scout covers. */
export const H3_ENGINE = 'minimax-h3'

/** What an agent asks for: H3's own files, or an image engine's models and LoRAs (the engine is named beside them). */
export const SCOUT_KINDS = ['checkpoint', 'lora', 'encoder', 'vae', 'image-model', 'image-lora'] as const
export type ScoutKind = (typeof SCOUT_KINDS)[number]

/** The engine roles each kind of ask means. */
const ROLES_OF_KIND: Record<ScoutKind, readonly string[]> = {
  checkpoint: ['model'], lora: ['lora'], encoder: ['text-encoder'], vae: ['vae', 'audio-vae'], 'image-model': ['model'], 'image-lora': ['lora'],
}
const isImageKind = (kind: ScoutKind) => kind === 'image-model' || kind === 'image-lora'

/** The roles in the order a file is read as one: models and LoRAs first. */
const ROLE_ORDER = ['model', 'lora', 'text-encoder', 'vae', 'audio-vae', 'control', 'embedding'] as const

const ROLE_WORDS: Record<string, string> = {
  model: 'models', lora: 'LoRAs', 'text-encoder': 'text encoders', vae: 'video VAEs', 'audio-vae': 'audio VAEs', control: 'control patches', embedding: 'embeddings',
}
/** A role's files in words ("LoRAs", "text encoders"). */
export const roleWords = (role: string, label?: string) => ROLE_WORDS[role] ?? `${(label ?? role).toLowerCase()}s`

/** One kind of file an engine loads, as the scout reads it (the engine's role without what the scout never needs). */
export type ScoutRoleRule = Pick<EngineModelRole, 'role' | 'label' | 'kinds' | 'families' | 'sources' | 'folder'>

/**
 * A family set: one engine's roles in Weightroom's vocabulary, and the Weightroom target its files are listed and checked against.
 * MiniMax H3's set covers its checkpoints and LoRAs, its Qwen3-VL text encoder and its video and audio VAEs (and its control patch and
 * embeddings); an image engine's set covers every line of it (all the families its model and LoRA roles take).
 */
export type ScoutSet = {
  /** `h3` or `image:<engine>` */
  id: string
  engine: string
  /** the engine's full name (app/catalog): "MiniMax H3", "Qwen-Image 2.1" */
  label: string
  short: string
  /** Weightroom's target for the engine: its library lists the files this target takes, and `resolve` checks a version's fit against it */
  target: string
  /** a video engine: its Hub repos are not text-to-image models */
  video: boolean
  roles: Record<string, ScoutRoleRule>
}

/** The set for one engine of the registry (video: MiniMax H3; image: any image engine). */
export function scoutSet(registry: EngineRegistry, engineId: string): ScoutSet {
  const engine = registry.get(engineId)
  if (!engine || (engine.runtime !== 'comfyui-video' && engine.runtime !== 'comfyui-image')) throw new ScoutProblem(`${engineId} is not an engine the model scout covers.`)
  const roles: Record<string, ScoutRoleRule> = {}
  for (const name of new Set<string>([...ROLE_ORDER, ...engine.roles.map((role) => role.role)])) {
    const role = registry.role(engine.id, name)
    if (role) roles[name] = { role: role.role, label: role.label, kinds: role.kinds, families: role.families, ...(role.sources ? { sources: role.sources } : {}), ...(role.folder ? { folder: role.folder } : {}) }
  }
  return { id: engine.id === H3_ENGINE ? 'h3' : `image:${engine.id}`, engine: engine.id, label: engine.label, short: engine.short, target: engine.target, video: engine.runtime === 'comfyui-video', roles }
}

/** Every set the scout can install into: MiniMax H3's, then each image engine's. */
export function allScoutSets(registry: EngineRegistry): ScoutSet[] {
  return [...registry.video.filter((engine) => engine.id === H3_ENGINE), ...registry.image].map((engine) => scoutSet(registry, engine.id))
}

const same = (text: string, wanted: string) => text.trim().toLowerCase() === wanted.trim().toLowerCase()

/**
 * The set and roles one ask means. H3's kinds (checkpoint, lora, encoder, vae) are MiniMax H3's; image-model and image-lora need
 * the image engine named (any engine of the registry, by id, name or short name). Nothing is chosen for the agent: a missing or
 * wrong engine is refused with the call that works.
 */
export function setForKind(registry: EngineRegistry, kind: ScoutKind, engine?: string | null): { set: ScoutSet; roles: string[] } {
  if (isImageKind(kind)) {
    const images = registry.image
    const example = `scout_models(kind="${kind}", engine="${images[0]?.id ?? 'sdxl'}", query="...")`
    if (!engine?.trim()) throw new ScoutProblem(`Name the image engine for ${kind}: ${images.map((item) => item.id).join(', ')}.`, example)
    const found = images.find((item) => [item.id, item.label, item.short].some((name) => same(name, engine)))
    if (!found) throw new ScoutProblem(`"${engine}" is not an image engine. The image engines are ${images.map((item) => item.id).join(', ')}.`, example)
    const set = scoutSet(registry, found.id)
    return { set, roles: ROLES_OF_KIND[kind].filter((role) => set.roles[role]) }
  }
  const h3 = registry.video.find((item) => item.id === H3_ENGINE)
  if (!h3) throw new ScoutProblem(`This workspace has no ${H3_ENGINE} engine declared.`)
  if (engine?.trim() && ![h3.id, h3.label, h3.short].some((name) => same(name, engine))) {
    throw new ScoutProblem(`${kind} means ${h3.label}'s files. For an image engine's models and LoRAs use kind image-model or image-lora with engine="${engine.trim()}".`, `scout_models(kind="image-${kind === 'lora' ? 'lora' : 'model'}", engine="${engine.trim()}", query="...")`)
  }
  const set = scoutSet(registry, h3.id)
  return { set, roles: ROLES_OF_KIND[kind].filter((role) => set.roles[role]) }
}

// ---- where a search looks ------------------------------------------------------------------------

const searchable = (family: Pick<Family, 'aliases'> | undefined) => Boolean(family && (family.aliases.civitaiBaseModel?.length || family.aliases.hfBaseModel?.length || family.aliases.hfTags?.length))
const sourceWords = (source: string) => source === 'hf' ? 'the Hugging Face Hub' : source === 'modelscope' ? 'ModelScope' : source === 'civitai' ? 'Civitai' : source

/** What a search covers for some roles of a set. */
export type Coverage = {
  /** the Weightroom families the store is asked about for the roles: those it can be searched by (a base model or tags), else all of them */
  families: string[]
  /** Civitai's base model labels of those families */
  baseModels: string[]
  /** the Weightroom kinds of the roles */
  kinds: Kind[]
  /** the families the Hub is asked about: the set's native ones it can be searched by (a single family gives the Hub's tag filter; several mean none) */
  hub: string[]
  /** a store can be searched for the roles' families by their base model or tags (else the words alone narrow it) */
  searchable: boolean
}

/**
 * The exact families and kinds a search covers for these roles of a set, from Weightroom's families (with their parents). A role
 * a source never holds (H3's text encoder and VAEs are Hub files) is refused for the other one, naming the source to use.
 */
export function coverage(set: ScoutSet, roleNames: readonly string[], families: readonly Family[], source: SourceId): Coverage {
  const rules = roleNames.flatMap((name) => set.roles[name] ? [set.roles[name]] : [])
  if (!rules.length) throw new ScoutProblem(`${set.label} loads no ${roleNames.map((name) => roleWords(name)).join(' or ')} from the model library.`)
  const reachable = rules.filter((rule) => !rule.sources || rule.sources.includes(source))
  if (!reachable.length) {
    const only = [...new Set(rules.flatMap((rule) => rule.sources ?? []))]
    throw new ScoutProblem(`${set.label}'s ${rules.map((rule) => roleWords(rule.role, rule.label)).join(' and ')} come from ${only.map(sourceWords).join(' or ')} only.`, `scout_models(kind="${rules[0].role === 'text-encoder' ? 'encoder' : 'vae'}", source="${only[0]}")`)
  }
  const ground = { families }
  const fitting = (list: readonly ScoutRoleRule[]) => families.filter((family) => list.some((rule) => roleFits(rule, lineageOf(ground, family.id))))
  const covered = fitting(reachable)
  if (!covered.length) throw new ScoutProblem(`The model library knows no model family for ${reachable.map((rule) => roleWords(rule.role, rule.label)).join(' or ')} of ${set.label} yet.`)
  const asked = covered.filter(searchable)
  const askedFamilies = asked.length ? asked : covered
  const every = Object.values(set.roles)
  const wide = fitting(every).filter(searchable)
  const native = wide.filter((family) => every.some((rule) => roleFit(rule, lineageOf(ground, family.id)) === 'native'))
  return {
    families: askedFamilies.map((family) => family.id),
    baseModels: civitaiBaseModels(ground, askedFamilies.map((family) => family.id)),
    kinds: [...new Set(reachable.flatMap((rule) => rule.kinds))] as Kind[],
    hub: (native.length ? native : wide).map((family) => family.id),
    searchable: asked.length > 0,
  }
}

// ---- where a found file belongs --------------------------------------------------------------------

export type ScoutPlace = {
  /** what it is on the engine; null for anything else (a kind the engine never loads) */
  role: string | null
  /** the engine can load it */
  usable: boolean
  /** made for the engine's own family (native) or one it also takes (compatible) */
  fit: 'native' | 'compatible' | null
}

const takesSource = (rule: ScoutRoleRule, source?: string) => !rule.sources || !source || rule.sources.includes(source)

/**
 * Where a found model or file belongs on a set: the first role (models and LoRAs first) whose kinds and families take it. A kind
 * a role takes in another family is that role, not usable. An unknown family fits (as for installed models); a file from a source
 * a role never takes (a Civitai text encoder) is not usable.
 */
export function placeOf(set: ScoutSet, families: readonly Pick<Family, 'id' | 'parent' | 'aliases'>[], item: { kind: string | null; family: string | null; source?: string }): ScoutPlace {
  const chain = lineageOf({ families }, item.family)
  const takes = item.kind ? ROLE_ORDER.filter((name) => set.roles[name]?.kinds.includes(item.kind!)) : []
  const fitting = takes.filter((name) => roleFits(set.roles[name]!, chain) && takesSource(set.roles[name]!, item.source))
  const role = fitting[0] ?? takes[0] ?? null
  if (!role) return { role: null, usable: false, fit: null }
  const usable = fitting.includes(role)
  return { role, usable, fit: usable ? roleFit(set.roles[role]!, chain) : null }
}

/** Whether a repo's family fits any role of the set (a Hub repo holds files of several roles: H3's repack holds its model, encoder and VAEs). */
export function setTakesFamily(set: ScoutSet, families: readonly Pick<Family, 'id' | 'parent' | 'aliases'>[], family: string | null): boolean {
  if (!family) return false
  const chain = lineageOf({ families }, family)
  return Object.values(set.roles).some((rule) => roleFits(rule, chain))
}

/** The roles whose ComfyUI loader folder this is (`diffusion_models`, `vae`…), in role order. */
export function rolesInFolder(set: ScoutSet, folder: string | null): string[] {
  return folder ? ROLE_ORDER.filter((name) => set.roles[name]?.folder === folder) : []
}

// ---- refs -------------------------------------------------------------------------------------------

/** A store model as the scout names it: `civitai:257749`, `civitai:257749@301`, `hf:org/repo`, `hf:org/repo:file.safetensors`. */
export type ModelRef = { source: SourceId; id: string; /** a Civitai version, or a Hub revision */ version: string | null; /** a file of a Hub repo */ path: string | null }

/** The ref text results give and `install_model` takes. */
export const refText = (ref: ModelRef) => `${ref.source}:${ref.id}${ref.version ? `@${ref.version}` : ''}${ref.path ? `:${ref.path}` : ''}`

/** A ref (or a pasted Civitai or Hub link) as a store model; refused with the spellings that work. */
export function parseModelRef(text: string): ModelRef {
  const wrong = new ScoutProblem(`"${text}" is not a model ref: write source:id as results give it (civitai:257749, hf:org/repo, hf:org/repo:file.safetensors).`)
  let ref: Reference
  try { ref = parseReference(text) } catch { throw wrong }
  if (ref.source === 'civitai' && ref.modelId != null) return { source: 'civitai', id: String(ref.modelId), version: ref.versionId != null ? String(ref.versionId) : null, path: null }
  if (ref.source === 'hf' || ref.source === 'modelscope') return { source: ref.source, id: ref.repo, version: ref.revision ?? null, path: ref.path ?? null }
  throw wrong
}

/** The Weightroom Browse route of an installed record's source (`civitai/376130`, `hf/org/repo`), from its pinned reference; null for a file with no store page. */
export function storeRouteOf(sourceRef: string): string | null {
  const civitai = /^civitai:(\d+)/.exec(sourceRef)
  if (civitai) return `civitai/${civitai[1]}`
  const hf = /^hf:([^@:\s]+\/[^@:\s]+)/.exec(sourceRef)
  if (hf) return `hf/${hf[1]}`
  const ms = /^(?:ms|modelscope):([^@:\s]+\/[^@:\s]+)/.exec(sourceRef)
  return ms ? `modelscope/${ms[1]}` : null
}

/** A size in bytes as gigabytes with one decimal; null for none. */
export const gigabytes = (bytes: number | null | undefined) => bytes ? Math.round(bytes / 1e8) / 10 : null

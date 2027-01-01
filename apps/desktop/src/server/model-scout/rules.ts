import type { Family } from '../../../../../infrastructure/weightroom/packages/core/src/types'
import { roleFits, type EngineModelRole } from '~/lib/engines'
import { lineOfModel, lineTitle, type EngineLine } from '~/lib/image-inference/lines'
import type { ImagePrompting } from '~/lib/image-inference/prompting'

/**
 * Where the model scout looks and what it may use (server/model-scout/tools.ts), as plain rules: the content
 * a task asks for within the workspace's NSFW setting; the exact Weightroom families a search covers for a role on the
 * session's engine line (models of that line; LoRAs made for it and the lines under it, or every LoRA its engine loads);
 * and where a found model belongs: the line it is for, whether this session can use it, and how the engine takes a LoRA.
 * Pure: the server reads Weightroom's taxonomy and the session's pin and passes them in.
 */

export const SCOUT_CONTENT = ['any', 'sfw', 'nsfw'] as const
export type ScoutContent = (typeof SCOUT_CONTENT)[number]

/** The content the scout looks at: what the task asks for within the workspace's NSFW setting; null when it asks for adult content the workspace hides. */
export function scoutContent(asked: ScoutContent, nsfwAllowed: boolean): ScoutContent | null {
  if (nsfwAllowed) return asked
  return asked === 'nsfw' ? null : 'sfw'
}

/** Whether a model with this NSFW flag is shown for the content. */
export const contentShows = (content: ScoutContent, nsfw: boolean) => content === 'any' || nsfw === (content === 'nsfw')

/**
 * What a found file is on the engine: its model, a LoRA, for a video engine its control patch or an embedding, and on a host
 * that also makes songs (Video › Scratch) a checkpoint of its music engine (`music`, MiniMax Music 3).
 */
export type ScoutRole = 'model' | 'lora' | 'control' | 'embedding' | 'music'

type RoleRule = Pick<EngineModelRole, 'kinds' | 'families'>

/** The roles in the order a kind is read as one: models and LoRAs first. */
const ROLE_ORDER: readonly ScoutRole[] = ['model', 'lora', 'control', 'embedding', 'music']

/**
 * What the rules read: the engine and its roles (every engine has model and LoRA; a video engine may also take control
 * patches and embeddings, and its host's music engine's checkpoints as `music`), the engine lines (none for a video engine),
 * the session's line, and Weightroom's families.
 */
export type ScoutGround = {
  engine: string
  roles: { model: RoleRule; lora: RoleRule } & Partial<Record<'control' | 'embedding' | 'music', RoleRule>>
  /** only families a store can be searched by (some alias): a video engine's audio VAE family has none, and would stop the Hub's family filter */
  aliased?: boolean
  prompting: ImagePrompting
  lines: readonly EngineLine[]
  /** the session's line; null for a session made before lines (any line of its engine) */
  line: EngineLine | null
  families: readonly Pick<Family, 'id' | 'parent' | 'aliases'>[]
}

/** A family and its parents, most specific first, from Weightroom's taxonomy; empty for none. */
export function lineageOf(ground: Pick<ScoutGround, 'families'>, family: string | null): string[] {
  const chain: string[] = []
  for (let current = family; current && !chain.includes(current); current = ground.families.find((item) => item.id === current)?.parent ?? null) chain.push(current)
  return chain
}

/** How a role takes a lineage: the fit of the first of its families that matches, null when none does or the family is unknown. */
export function roleFit(role: Pick<EngineModelRole, 'families'>, lineage: readonly string[]): 'native' | 'compatible' | null {
  if (!lineage.length) return null
  return role.families.find((family) => 'is' in family ? lineage[0] === family.is : lineage.includes(family.within))?.fit ?? null
}

const searchable = (family: Pick<Family, 'aliases'>) => Boolean(family.aliases.civitaiBaseModel?.length || family.aliases.hfBaseModel?.length || family.aliases.hfTags?.length)

/**
 * The exact Weightroom families a search covers for a role: models of the session's line (any line of the engine for a
 * session without one); LoRAs made for the line and the lines under it, or with `wide` every LoRA the engine loads.
 */
export function scoutFamilies(ground: ScoutGround, role: ScoutRole, wide = false): string[] {
  const line = ground.line
  const rule = ground.roles[role]
  if (!rule) return []
  return ground.families.filter((family) => {
    if (ground.aliased && !searchable(family)) return false
    const chain = lineageOf(ground, family.id)
    if (!roleFits(rule, chain)) return false
    if (!line) return true
    if (role === 'model') return lineOfModel(ground.prompting, ground.engine, chain) === line.id
    return role !== 'lora' || wide || !line.families.length || chain.some((id) => line.families.includes(id))
  }).map((family) => family.id)
}

/**
 * The families of a search the engine runs natively: every model family of the line, and the LoRA families made for the
 * engine's own family. The Hub ANDs its tag filters, so a search over several families has no family filter at all there
 * and reads every model of the Hub; searched for these alone it stays on the engine. All of them when none is native.
 */
export function nativeFamilies(ground: ScoutGround, families: readonly string[], role: ScoutRole | undefined): string[] {
  const native = families.filter((id) => {
    const chain = lineageOf(ground, id)
    if (role === 'control' || role === 'embedding' || role === 'music') return Boolean(ground.roles[role]) && roleFit(ground.roles[role]!, chain) === 'native'
    return (role !== 'lora' && roleFits(ground.roles.model, chain)) || (role !== 'model' && roleFit(ground.roles.lora, chain) === 'native')
  })
  return native.length ? native : [...families]
}

/** Civitai's base model labels for these families (Weightroom's aliases), to narrow a search to exactly them. */
export function civitaiBaseModels(ground: Pick<ScoutGround, 'families'>, families: readonly string[]): string[] {
  return [...new Set(families.flatMap((id) => ground.families.find((family) => family.id === id)?.aliases.civitaiBaseModel ?? []))]
}

export type ScoutPlace = {
  /** what it is on the engine; null for anything else (a VAE, another engine's kind) */
  role: ScoutRole | null
  /** the line it is for ("SDXL › Pony"); null when its family is unknown */
  line: string | null
  /** this session can use it: a model of the session's line, a LoRA its engine loads */
  usable: boolean
  /** a LoRA's fit: made for the engine's own family (native) or one it also takes (compatible) */
  fit: 'native' | 'compatible' | null
}

/**
 * Where a found model belongs for this session. A kind two roles take (a checkpoint: the engine's model, or the music engine's)
 * goes to the role whose families take it, else to the first role of its kind.
 */
export function scoutPlace(ground: ScoutGround, item: { kind: string | null; family: string | null }): ScoutPlace {
  const chain = lineageOf(ground, item.family)
  const takes = item.kind ? ROLE_ORDER.filter((name) => ground.roles[name]?.kinds.includes(item.kind!)) : []
  const role: ScoutRole | null = takes.find((name) => roleFits(ground.roles[name]!, chain)) ?? takes[0] ?? null
  if (!role) return { role: null, line: null, usable: false, fit: null }
  // an unknown family is the engine's own line, as for installed models (lines.ts modelOnLine)
  const id = lineOfModel(ground.prompting, ground.engine, chain)
  const line = chain.length && id ? lineTitle(ground.lines, id) : null
  if (role === 'model') return { role, line, usable: roleFits(ground.roles.model, chain) && (!ground.line || id === ground.line.id), fit: null }
  const rule = ground.roles[role]!
  return { role, line, usable: roleFits(rule, chain), fit: roleFit(rule, chain) }
}

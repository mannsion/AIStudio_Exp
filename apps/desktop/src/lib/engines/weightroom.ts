import type { HostUse } from '../../../../../infrastructure/weightroom/packages/core/src/storage'
import type { EngineModelRule, EngineRegistry } from './registry'

/**
 * What the app supports, in Weightroom's own vocabulary (`infrastructure/weightroom/packages/core/src/configuration.ts`),
 * derived once from the engine registry (one rule per engine role) so Weightroom's search/vocabulary/taxonomy/
 * targets/library/downloads scope matches exactly what the app's engines can use. NSFW is not an engine fact: the caller passes the current ceiling
 * (src/lib/models-policy/policy.ts `nsfwCeiling`, applied across every open workspace). Pure and deterministic:
 * same registry + same `nsfw.allowed` always produce the same value (byte-for-byte after JSON encoding).
 */
export type WeightroomConfiguration = {
  rules?: EngineModelRule[]
  nsfw?: { allowed: boolean; safeRating?: string; hiddenWords?: string[] }
  by?: string
  /** What AIStudio uses by file, so Weightroom's Storage names the user and refuses to remove a pinned one unforced */
  uses?: HostUse[]
}

/** `stages` of `infrastructure/configuration/models/comfyui.json`: the files each stage fetches (`as` is `<ComfyUI folder>/<name>`). */
export type ManifestStages = Record<string, { as: string; sha256?: string }[]>

/** A file the app names outside an engine declaration: a stage's files, or a loader name some stage holds. */
export type ExtraUse = { by: string; stage?: string; names?: string[] }

const SHA256 = /^[0-9a-f]{64}$/

function manifestUse(item: { as: string; sha256?: string }, by: string, pinned: boolean): HostUse | null {
  const slash = item.as.indexOf('/')
  const sha256 = item.sha256 && SHA256.test(item.sha256) ? item.sha256 : undefined
  if (slash <= 0 || slash === item.as.length - 1) return sha256 ? { by, pinned, sha256 } : null
  return { by, pinned, ...sha256 ? { sha256 } : {}, link: { view: 'comfyui', folder: item.as.slice(0, slash), name: item.as.slice(slash + 1) } }
}

/** Every file of every manifest stage, pinned: the app fetches them for what it runs, so removing one is refused unless forced. */
export function stageUses(stages: ManifestStages): HostUse[] {
  return Object.keys(stages).sort().flatMap((stage) => stages[stage]!.flatMap((item) => manifestUse(item, `AIStudio · ${stage} stage`, true) ?? []))
}

const STAGE_KEYS = new Set(['stage', 'support', 'standardStage'])

/** Strings an engine declaration holds, and the stage names it points at (`offers` are alternatives it never reads). */
function referenced(value: unknown, strings: Set<string>, stageNames: Set<string>, key = ''): void {
  if (typeof value === 'string') { (STAGE_KEYS.has(key) ? stageNames : strings).add(value); return }
  if (Array.isArray(value)) { for (const item of value) referenced(item, strings, stageNames, key === 'stages' ? 'stage' : key); return }
  if (value && typeof value === 'object') {
    for (const [name, item] of Object.entries(value)) if (name !== 'offers') referenced(item, strings, stageNames, key === 'stages' ? 'stage' : name)
  }
}

/**
 * The files each engine reads, named in plain words, never pinned (the stage uses pin them): every file name or stage an engine
 * declaration holds (its model, ControlNet, LoRAs, support files) that the manifest places, plus the extra names the app reads
 * outside an engine (`extras`). A name no manifest stage holds is left out: nothing says where it lives.
 */
export function engineUses(registry: EngineRegistry, stages: ManifestStages, extras: ExtraUse[] = []): HostUse[] {
  const byName = new Map<string, { as: string; sha256?: string }[]>()
  for (const items of Object.values(stages)) for (const item of items) {
    const name = item.as.slice(item.as.indexOf('/') + 1)
    byName.set(name, [...byName.get(name) ?? [], item])
  }
  const found = new Map<string, HostUse>()
  const add = (by: string, items: { as: string; sha256?: string }[]) => {
    for (const item of items) {
      const use = manifestUse(item, by, false)
      if (use) found.set(`${by}\n${use.link ? `${use.link.folder}/${use.link.name}` : use.sha256}`, use)
    }
  }
  for (const engine of [...registry.all, ...registry.vision]) {
    const strings = new Set<string>()
    const stageNames = new Set<string>()
    referenced(engine, strings, stageNames)
    const by = `AIStudio · ${engine.label}`
    for (const name of strings) add(by, byName.get(name) ?? [])
    for (const stage of stageNames) add(by, stages[stage] ?? [])
  }
  for (const extra of extras) {
    add(extra.by, extra.stage ? stages[extra.stage] ?? [] : [])
    for (const name of extra.names ?? []) add(extra.by, byName.get(name) ?? [])
  }
  return [...found.values()]
}

/** One Weightroom rule per engine role, so a family wanted for one kind (a checkpoint family, a VAE family) never opens other kinds. */
export function weightroomConfiguration(registry: EngineRegistry, nsfw: { allowed: boolean }, files?: { stages: ManifestStages; extras?: ExtraUse[] }): WeightroomConfiguration {
  return { rules: registry.modelRules(), nsfw: { allowed: nsfw.allowed }, by: 'AIStudio', ...files ? { uses: [...stageUses(files.stages), ...engineUses(registry, files.stages, files.extras)] } : {} }
}

/**
 * A stable, deterministic hash of a configuration (FNV-1a over its sorted JSON form), used to skip pushing
 * Weightroom a configuration it was already given. Not cryptographic — only needs to be stable and cheap,
 * and must work identically on client and server, so it avoids `node:crypto`.
 */
export function configurationRevision(config: WeightroomConfiguration): string {
  const canonical = JSON.stringify(canonicalShape(config))
  let hash = 0x811c9dc5
  for (let i = 0; i < canonical.length; i++) {
    hash ^= canonical.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193)
  }
  return (hash >>> 0).toString(16).padStart(8, '0')
}

/** Normalizes a configuration to a stable shape before stringifying (rules as the registry sorts them, sorted top-level keys). */
function canonicalShape(config: WeightroomConfiguration): Record<string, unknown> {
  return {
    by: config.by ?? null,
    nsfw: config.nsfw
      ? { allowed: config.nsfw.allowed, hiddenWords: [...(config.nsfw.hiddenWords ?? [])].sort(), safeRating: config.nsfw.safeRating ?? null }
      : null,
    rules: (config.rules ?? []).map((rule) => JSON.stringify(rule)).sort(),
    uses: (config.uses ?? []).map((use) => JSON.stringify([use.by, use.pinned, use.sha256 ?? null, use.link?.view ?? null, use.link?.folder ?? null, use.link?.name ?? null])).sort(),
  }
}

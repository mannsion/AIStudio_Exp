/**
 * A host app's configuration of weightroom (docs/design.md): what a host supports, in
 * weightroom's own vocabulary (family/kind/format/source ids, see families.ts/kinds.ts/types.ts), so
 * weightroom shows and searches only that. Weightroom stays app-agnostic — nothing here is
 * AIStudio-specific; a host states its own scope through `PUT /api/configure`
 * (packages/server/src/contract.ts) and every scoped endpoint applies it through `scopeOf`.
 *
 * The scope is a list of rules, each pairing kinds with the families they are wanted in (a host's
 * "LoRAs of the Krea 2 family", "GGUF LLMs of one family, from the Hub"), so a family wanted for one
 * kind never opens every other kind (an LLM family never shows image LoRAs, and a VAE family never
 * shows that family's checkpoints).
 */

import { FORMATS } from './types.ts'
import type { CivitaiSafeRating, Format, Kind, SourceId } from './types.ts'
import type { HostUse } from './storage.ts'
import { CIVITAI_SAFE_RATINGS } from './types.ts'
import { civitaiBaseModelsForFamily, civitaiTypesToFind } from './search.ts'
import { getFamily, isWithin } from './families.ts'
import { KINDS } from './kinds.ts'

const SOURCES: readonly (SourceId | 'local')[] = ['civitai', 'hf', 'modelscope', 'local']

/** A family a rule wants: exactly it (`is`), or it and everything descended from it (`within`). */
export type ConfigurationFamily = { is: string } | { within: string }

/** Some kinds, in some families, optionally only in some formats and from some sources. */
export type ConfigurationRule = {
  /** Kind ids (KINDS). */
  kinds: string[]
  /** The families these kinds are wanted in. */
  families: ConfigurationFamily[]
  /** File formats offered for them; absent or empty: any. */
  formats?: string[]
  /** Sources they come from; absent or empty: every source. */
  sources?: string[]
}

export type WeightroomConfiguration = {
  /** What is shown and searched: anything that matches one rule. Absent or empty: everything. */
  rules?: ConfigurationRule[]
  /** NSFW: `allowed: false` hides NSFW models everywhere (search, browse, model pages, library lists); `safeRating` and `hiddenWords` are the existing Civitai settings (withinRating in packages/source-civitai/src/client.ts, CIVITAI_SAFE_RATINGS). Absent: today's behavior. */
  nsfw?: { allowed: boolean; safeRating?: CivitaiSafeRating; hiddenWords?: string[] }
  /** Who configured it, e.g. "AIStudio", shown in the UI. */
  by?: string
  /** What the host uses, by a file's sha256 or its view placement: Storage names the user and refuses to remove a pinned one unforced (at most 20000). */
  uses?: HostUse[]
}

const MAX_USES = 20000
const SHA256 = /^[0-9a-f]{64}$/

const familyId = (family: ConfigurationFamily) => 'is' in family ? family.is : family.within

/** Validation errors for a configuration body (unknown family/kind/format/source/safeRating ids); empty when it's valid. */
export function validateConfiguration(configuration: WeightroomConfiguration): string[] {
  const errors: string[] = []
  // A host on an older contract (e.g. flat `families`/`kinds`) is refused, not silently left unscoped.
  for (const key of Object.keys(configuration ?? {})) if (!['rules', 'nsfw', 'by', 'uses'].includes(key)) errors.push(`Unknown field "${key}".`)
  for (const [index, rule] of (configuration.rules ?? []).entries()) {
    if (!Array.isArray(rule?.kinds) || !rule.kinds.length) errors.push(`Rule ${index + 1} names no kinds.`)
    if (!Array.isArray(rule?.families) || !rule.families.length) errors.push(`Rule ${index + 1} names no families.`)
    for (const id of rule?.kinds ?? []) if (!KINDS.some((kind) => kind.id === id)) errors.push(`Unknown kind "${id}".`)
    for (const family of rule?.families ?? []) {
      const id = family && typeof family === 'object' ? ('is' in family ? family.is : 'within' in family ? family.within : undefined) : undefined
      if (typeof id !== 'string' || !getFamily(id)) errors.push(`Unknown family "${String(id)}".`)
    }
    for (const id of rule?.formats ?? []) if (!(FORMATS as string[]).includes(id)) errors.push(`Unknown format "${id}".`)
    for (const id of rule?.sources ?? []) if (!(SOURCES as string[]).includes(id)) errors.push(`Unknown source "${id}".`)
  }
  if (configuration.uses !== undefined) {
    if (!Array.isArray(configuration.uses)) errors.push('uses must be a list.')
    else if (configuration.uses.length > MAX_USES) errors.push(`uses holds at most ${MAX_USES} entries.`)
    else {
      for (const [index, use] of configuration.uses.entries()) {
        const at = `Use ${index + 1}`
        if (typeof use?.by !== 'string' || !use.by.trim() || use.by.length > 200) errors.push(`${at} needs "by": 1 to 200 characters.`)
        if (typeof use?.pinned !== 'boolean') errors.push(`${at} needs "pinned": true or false.`)
        const hasSha = use?.sha256 !== undefined
        const hasLink = use?.link !== undefined
        if (!hasSha && !hasLink) errors.push(`${at} needs a "sha256" or a "link".`)
        if (hasSha && (typeof use.sha256 !== 'string' || !SHA256.test(use.sha256))) errors.push(`${at} has a "sha256" that is not 64 hex characters.`)
        if (hasLink) {
          const link = use.link
          const parts = [link?.folder, link?.name]
          if (link?.view !== 'comfyui' && link?.view !== 'llm') errors.push(`${at} has a link with an unknown view.`)
          else if (parts.some((part) => typeof part !== 'string' || !part || part.startsWith('/') || part.includes('\\') || part.split('/').some((seg) => seg === '..'))) {
            errors.push(`${at} has an invalid link folder or name.`)
          }
        }
      }
    }
  }
  const safeRating = configuration.nsfw?.safeRating
  if (safeRating && !CIVITAI_SAFE_RATINGS.some((rating) => rating.id === safeRating)) errors.push(`Unknown nsfw.safeRating "${safeRating}".`)
  return errors
}

/** The scope one configuration puts on every weightroom endpoint — built once, applied everywhere (search, vocabulary, taxonomy/targets, library, resolve/downloads). */
export type Scope = {
  configuration: WeightroomConfiguration
  /** Whether any rule narrows anything (false: everything is in scope). */
  scoped: boolean
  nsfwAllowed: boolean
  /** Is this family wanted by any rule (for that source); a null/unknown family is never hidden on family alone. */
  allowsFamily(family: string | null, source?: SourceId): boolean
  /** Is this kind wanted by any rule (for that source); a null/unknown kind is never hidden on kind alone. */
  allowsKind(kind: Kind | null, source?: SourceId): boolean
  /** An item that isn't itself NSFW is always allowed; one that is needs nsfw.allowed. */
  allowsNsfw(nsfw: boolean | undefined): boolean
  /** Does one rule take this item (its unknown attributes never count against it), and is its NSFW allowed. */
  allowsItem(item: { kind: Kind | null; family: string | null; format?: Format | null; nsfw?: boolean; source?: SourceId }): boolean
  /** Civitai `types` the rules for Civitai allow (their kinds' Civitai types); null: no restriction. */
  civitaiTypes(): string[] | null
  /** Civitai `baseModels` the rules for Civitai allow (their families', with descendants for `within`); null: no restriction. */
  civitaiBaseModels(): string[] | null
}

/** Build the scope a configuration puts on every endpoint. An absent/empty configuration scopes nothing (today's behavior). */
export function scopeOf(configuration: WeightroomConfiguration | null | undefined): Scope {
  const config = configuration ?? {}
  const rules = config.rules?.length ? config.rules : null
  const nsfwAllowed = config.nsfw ? config.nsfw.allowed !== false : true

  const forSource = (rule: ConfigurationRule, source?: SourceId) => !source || !rule.sources?.length || rule.sources.includes(source)
  const familyMatches = (wanted: ConfigurationFamily, family: string) => 'is' in wanted ? wanted.is === family : isWithin(family, wanted.within)
  const takes = (rule: ConfigurationRule, item: { kind: Kind | null; family: string | null; format?: Format | null; source?: SourceId }) =>
    forSource(rule, item.source)
    && (item.kind == null || rule.kinds.includes(item.kind))
    && (item.family == null || rule.families.some((wanted) => familyMatches(wanted, item.family!)))
    && (item.format == null || !rule.formats?.length || rule.formats.includes(item.format))

  function allowsFamily(family: string | null, source?: SourceId): boolean {
    if (!rules || family == null) return true
    return rules.some((rule) => forSource(rule, source) && rule.families.some((wanted) => familyMatches(wanted, family)))
  }
  function allowsKind(kind: Kind | null, source?: SourceId): boolean {
    if (!rules || kind == null) return true
    return rules.some((rule) => forSource(rule, source) && rule.kinds.includes(kind))
  }
  function allowsNsfw(nsfw: boolean | undefined): boolean {
    return !nsfw || nsfwAllowed
  }
  function allowsItem(item: { kind: Kind | null; family: string | null; format?: Format | null; nsfw?: boolean; source?: SourceId }): boolean {
    return (!rules || rules.some((rule) => takes(rule, item))) && allowsNsfw(item.nsfw)
  }
  const sourceRules = (source: SourceId) => (rules ?? []).filter((rule) => forSource(rule, source))
  function civitaiTypes(): string[] | null {
    if (!rules) return null
    return [...new Set(sourceRules('civitai').flatMap((rule) => rule.kinds.flatMap((kind) => civitaiTypesToFind(kind as Kind))))]
  }
  function civitaiBaseModels(): string[] | null {
    if (!rules) return null
    return [...new Set(sourceRules('civitai').flatMap((rule) => rule.families.flatMap((wanted) =>
      'is' in wanted ? civitaiBaseModelsForFamily(wanted.is) : civitaiBaseModelsForFamily(wanted.within, { lineage: true }))))]
  }

  return { configuration: config, scoped: Boolean(rules), nsfwAllowed, allowsFamily, allowsKind, allowsNsfw, allowsItem, civitaiTypes, civitaiBaseModels }
}

/** The family ids a configuration names (for display): exact and lineage roots alike. */
export function configuredFamilies(configuration: WeightroomConfiguration | null | undefined): string[] {
  return [...new Set((configuration?.rules ?? []).flatMap((rule) => rule.families.map(familyId)))]
}

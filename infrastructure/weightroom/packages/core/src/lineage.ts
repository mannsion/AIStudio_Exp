import type { ForgeParent, License, MergeParent } from './types.ts'

/**
 * What a model made from other models inherits (docs/design.md, "Forged LoRAs"): the most restrictive of its parents'
 * licenses, and a card section naming them. Pure, so the library and the UI use the same words.
 */

/**
 * The license that satisfies every given license at once: commercial uses only where all allow them, derivatives only
 * when all allow them, credit and a different license when any asks for them. One distinct license stays as it is;
 * several are named together. Undefined when there is none.
 */
export function intersectLicenses(licenses: (License | undefined | null)[]): License | undefined {
  const given = licenses.filter((license): license is License => Boolean(license))
  if (!given.length) return undefined
  if (given.length === 1) return structuredClone(given[0])

  const names = [...new Set(given.map((license) => license.name ?? license.id).filter((name): name is string => Boolean(name)))]
  const ids = new Set(given.map((license) => license.id))
  const urls = new Set(given.map((license) => license.url))
  const same = names.length <= 1 && ids.size === 1 && urls.size === 1
  const merged: License = {}
  if (same) {
    if (given[0].id) merged.id = given[0].id
    if (given[0].name) merged.name = given[0].name
    if (given[0].url) merged.url = given[0].url
  } else if (names.length) {
    merged.name = names.join(' + ')
  }

  const commercial = given.map((license) => license.commercialUse).filter((uses): uses is string[] => Array.isArray(uses))
  if (commercial.length) merged.commercialUse = commercial.reduce((common, uses) => common.filter((use) => uses.includes(use)))
  const derivatives = given.map((license) => license.derivatives).filter((value): value is boolean => typeof value === 'boolean')
  if (derivatives.length) merged.derivatives = derivatives.every(Boolean)
  const credit = given.map((license) => license.credit).filter((value): value is boolean => typeof value === 'boolean')
  if (credit.length) merged.credit = credit.some(Boolean)
  if (given.some((license) => license.differentLicense)) merged.differentLicense = true
  return merged
}

const COMPONENTS_CHARS = 160

function componentsText(components: unknown): string {
  if (components == null) return ''
  const text = typeof components === 'string' ? components : JSON.stringify(components)
  return text.length > COMPONENTS_CHARS ? `${text.slice(0, COMPONENTS_CHARS)}…` : text
}

/** The markdown "Lineage" section of a forged model's card: its parents (by hash, as their records can be deleted) and the recipe. */
export function lineageSection(parents: ForgeParent[], recipe?: Record<string, unknown>): string {
  const lines = ['## Lineage', '', 'Made in AIStudio from:', '']
  if (!parents.length) lines.push('- (no parents recorded)')
  for (const parent of parents) {
    const name = parent.version ? `${parent.name} (${parent.version})` : parent.name
    const parts = [`strength ${parent.strength}`, `sha256 \`${parent.sha256.slice(0, 12)}\``]
    if (parent.ref) parts.push(parent.ref)
    const components = componentsText(parent.components)
    if (components) parts.push(`components ${components}`)
    lines.push(`- **${name}**: ${parts.join(', ')}`)
  }
  if (recipe && Object.keys(recipe).length) {
    lines.push('', 'Recipe:', '', '```json', JSON.stringify(recipe, null, 2), '```')
  }
  return lines.join('\n')
}

/** The merge method a recipe names (`recipe.method`, else the model component's), for the card, the list and the UI; null when it names none. */
export function mergeMethod(recipe: Record<string, unknown> | undefined): string | null {
  if (!recipe) return null
  if (typeof recipe.method === 'string' && recipe.method.trim()) return recipe.method.trim()
  const model = recipe.model
  if (model && typeof model === 'object' && typeof (model as { method?: unknown }).method === 'string') return (model as { method: string }).method
  return null
}

/** The markdown "Lineage" section of a merged model's card: the method, its parents by role (by hash, as their records can be deleted) and the recipe. */
export function mergeLineageSection(parents: MergeParent[], recipe?: Record<string, unknown>): string {
  const method = mergeMethod(recipe)
  const lines = ['## Lineage', '', `Merged in AIStudio${method ? ` (${method})` : ''} from:`, '']
  if (!parents.length) lines.push('- (no parents recorded)')
  for (const parent of parents) {
    const name = parent.version ? `${parent.name} (${parent.version})` : parent.name
    const parts: string[] = [parent.role]
    if (parent.weight !== undefined) parts.push(`weight ${parent.weight}`)
    if (parent.family) parts.push(parent.family)
    parts.push(`sha256 \`${parent.sha256.slice(0, 12)}\``)
    if (parent.ref) parts.push(parent.ref)
    const detail = componentsText(parent.detail)
    if (detail) parts.push(`took ${detail}`)
    lines.push(`- **${name}**: ${parts.join(', ')}`)
  }
  if (recipe && Object.keys(recipe).length) {
    lines.push('', 'Recipe:', '', '```json', JSON.stringify(recipe, null, 2), '```')
  }
  return lines.join('\n')
}

const PARENT_CARD_CHARS = 1500

/** The markdown "Parent cards" section: each parent still in the library with its trigger words and its card text, clipped, so whoever reads the merged model's card knows what it descends from. Empty when no parent has anything to say. */
export function parentCardsSection(parents: { name: string; version?: string; triggerWords: string[]; card?: string }[]): string {
  const blocks: string[] = []
  for (const parent of parents) {
    const text = parent.card?.trim() ?? ''
    if (!text && !parent.triggerWords.length) continue
    const clipped = text.length > PARENT_CARD_CHARS ? `${text.slice(0, PARENT_CARD_CHARS)}…` : text
    const title = parent.version ? `${parent.name} (${parent.version})` : parent.name
    blocks.push([`### ${title}`, parent.triggerWords.length ? `Trigger words: ${parent.triggerWords.join(', ')}` : '', clipped].filter(Boolean).join('\n\n'))
  }
  return blocks.length ? ['## Parent cards', ...blocks].join('\n\n') : ''
}

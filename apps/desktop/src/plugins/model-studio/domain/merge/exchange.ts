import * as v from 'valibot'
import type { MergeRecipe, MergeSource } from '../../contracts/merge'
import { createMergeValidation } from '../../contracts/merge-validation'
import { refsOf } from './graph'

/**
 * Recipes as files people pass around: `recipeExport` writes a recipe with the models it names (their name, Weightroom record
 * and sha256), `parseRecipeImport` reads one back, checked. Importing never touches an experiment; the caller matches the
 * listed models to what Weightroom has (by sha256, then name) and decides what to do with the letters.
 */

export const RECIPE_FORMAT = 'aistudio.merge-recipe'
const IMPORT_LIMIT = 4 * 1024 * 1024

export type ExchangeSource = { id: string; name: string; record: string | null; sha256: string | null }
export type RecipeImport = { recipe: MergeRecipe; sources: ExchangeSource[] }

/** The letters a recipe uses, sorted: every component's models, LoRAs and the LoRA merge's base. */
function lettersOf(recipe: MergeRecipe): string[] {
  const letters = new Set<string>([...refsOf(recipe.model), ...refsOf(recipe.textEncoder), ...refsOf(recipe.vae)])
  for (const lora of recipe.loras) letters.add(lora.source)
  if (recipe.lora?.base) letters.add(recipe.lora.base)
  return [...letters].sort()
}

/** A recipe as pretty JSON with the models it uses (name, version, family, record, sha256), ready to share. */
export function recipeExport(recipe: MergeRecipe, sources: readonly MergeSource[]): string {
  const used = lettersOf(recipe).map((id) => {
    const source = sources.find((item) => item.id === id)
    return source
      ? { id, name: source.name, version: source.version, family: source.family, record: source.record, sha256: source.sha256 }
      : { id, name: id, version: null, family: null, record: null, sha256: null }
  })
  return JSON.stringify({ format: RECIPE_FORMAT, version: 1, architecture: recipe.architecture, sources: used, recipe }, null, 2)
}

const text = (value: unknown): string | null => (typeof value === 'string' && value ? value : null)

/**
 * A recipe from text: the exported file, or a bare recipe. The recipe is checked against the recipe schema; the models come back
 * as listed (or, for a bare recipe, just the letters it uses, named by letter). `{ problem }` says in plain words what is wrong.
 */
export function parseRecipeImport(input: string): RecipeImport | { problem: string } {
  if (input.length > IMPORT_LIMIT) return { problem: 'That file is too large to be a recipe.' }
  let data: unknown
  try { data = JSON.parse(input) } catch (error) { return { problem: `This is not valid JSON (${error instanceof Error ? error.message : 'unreadable'}).` } }
  if (!data || typeof data !== 'object' || Array.isArray(data)) return { problem: 'A recipe file is a JSON object.' }
  const file = data as Record<string, unknown>
  const wrapped = 'recipe' in file && typeof file.recipe === 'object'
  if (wrapped && file.format !== undefined && file.format !== RECIPE_FORMAT) return { problem: `This file is "${String(file.format)}", not a AIStudio merge recipe.` }
  if (wrapped && typeof file.version === 'number' && file.version > 1) return { problem: 'This recipe was written by a newer AIStudio; update to read it.' }
  let recipe: MergeRecipe
  try {
    recipe = createMergeValidation(null).parseMergeRecipe(wrapped ? file.recipe : data)
  } catch (error) {
    if (error instanceof v.ValiError) {
      const issue = error.issues[0]
      const where = v.getDotPath(issue)
      return { problem: `The recipe is not valid${where ? ` at ${where}` : ''}: ${issue.message}` }
    }
    return { problem: 'The recipe could not be read.' }
  }
  const listed: ExchangeSource[] = []
  if (wrapped && Array.isArray(file.sources)) {
    for (const entry of file.sources) {
      if (!entry || typeof entry !== 'object') continue
      const item = entry as Record<string, unknown>
      const id = text(item.id)
      if (!id || !/^[A-Z]{1,3}$/.test(id)) continue
      listed.push({ id, name: text(item.name) ?? id, record: text(item.record), sha256: text(item.sha256) })
    }
  }
  const sources = lettersOf(recipe).map((id) => listed.find((item) => item.id === id) ?? { id, name: id, record: null, sha256: null })
  return { recipe, sources }
}

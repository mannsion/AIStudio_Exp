import type { PromptStyle } from '../engines'
import type { ImageModelCatalog, ImageModelOption } from './catalog'
import { type ImagePrompting, presetFor } from './prompting'

/**
 * Engine lines: what a Make session is pinned to (src/plugins/image-edit/make). A line is one image engine
 * and one of its prompting presets (`engines/<engine>/<preset>`): the engine's own preset is the engine's line (SDXL,
 * Qwen 2.1), a family preset is a line under the one it extends (SDXL › Illustrious › NoobAI). A session on a line generates
 * only with models whose family selects that line's preset, so its prompting never changes under it. Lines come from the
 * agent docs in effect (the prompting), so a preset added there is a new line. Plain data, for the server and the UI.
 */
export type EngineLine = {
  /** `<engine>:<preset>`, e.g. "sdxl:illustrious"; an engine's own line repeats its id ("qwen-image:qwen-image"). */
  id: string
  engine: string
  preset: string
  /** The preset doc's title: "Illustrious XL", "Qwen-Image 2.1". */
  label: string
  /** The preset's short name (the engine's `short` for its own line, else `## Short name`): "Qwen 2.1", "Illustrious". */
  short: string
  /** The line it nests under (the preset it extends, else the engine's own line); null for an engine's own line. */
  parent: string | null
  /** 0 for an engine's own line, one more for each line it sits under. */
  depth: number
  /** What the line is for: the engine's description for its own line, the preset doc's intro for the others. */
  description: string
  /** How its prompts are written. */
  style: PromptStyle
  /** The Weightroom families its preset is for (empty for an engine's own line: models of no more specific family). */
  families: string[]
}

export const lineId = (engine: string, preset: string) => `${engine}:${preset}`

/** A line id's engine and preset, or null when it is not one. */
export function parseLineId(id: string): { engine: string; preset: string } | null {
  const match = /^([a-z][a-z0-9.-]*):([a-z0-9][a-z0-9-]*)$/.exec(id)
  return match ? { engine: match[1], preset: match[2] } : null
}

/** Every engine's lines: each engine's own line, then the lines under it depth first (presets in id order), engines in prompting order. */
export function engineLines(prompting: ImagePrompting): EngineLine[] {
  const lines: EngineLine[] = []
  for (const [engine, entry] of Object.entries(prompting)) {
    const own = entry.presets[0]
    if (!own) continue
    const known = new Set(entry.presets.map((preset) => preset.id))
    // a preset nests under the one it extends, else under the engine's own
    const parentOf = (presetId: string): string | null => {
      if (presetId === own.id) return null
      const preset = entry.presets.find((item) => item.id === presetId)
      return preset?.extends && preset.extends !== presetId && known.has(preset.extends) ? preset.extends : own.id
    }
    const seen = new Set<string>()
    const visit = (presetId: string, depth: number) => {
      const preset = entry.presets.find((item) => item.id === presetId)
      if (!preset || seen.has(presetId)) return
      seen.add(presetId)
      const parent = parentOf(presetId)
      lines.push({
        id: lineId(engine, preset.id), engine, preset: preset.id, label: preset.label, short: preset.short,
        parent: parent ? lineId(engine, parent) : null, depth,
        description: (preset === own ? entry.description || preset.about : preset.about || entry.description) ?? '',
        style: preset.style, families: preset.families,
      })
      for (const child of entry.presets.filter((item) => item !== own && parentOf(item.id) === preset.id).sort((a, b) => a.id.localeCompare(b.id))) visit(child.id, depth + 1)
    }
    visit(own.id, 0)
  }
  return lines
}

/** The line with this id, or null. */
export function lineById(lines: readonly EngineLine[], id: string): EngineLine | null {
  return lines.find((line) => line.id === id) ?? null
}

/**
 * The line a name means, for agents and pickers: its id, else its short name or label, else its preset id, else the
 * engine id (the engine's own line), ignoring case. Null when nothing matches.
 */
export function findLine(lines: readonly EngineLine[], text: string): EngineLine | null {
  const wanted = text.trim().toLowerCase()
  if (!wanted) return null
  return lines.find((line) => line.id === wanted)
    ?? lines.find((line) => line.short.toLowerCase() === wanted)
    ?? lines.find((line) => line.label.toLowerCase() === wanted)
    ?? lines.find((line) => line.preset === wanted)
    ?? lines.find((line) => line.engine === wanted && line.depth === 0)
    ?? null
}

/** The lines from the engine's own down to this one ("SDXL", "Illustrious", "NoobAI"); empty when the id is unknown. */
export function linePath(lines: readonly EngineLine[], id: string): EngineLine[] {
  const path: EngineLine[] = []
  let current = lineById(lines, id)
  while (current && !path.includes(current)) {
    path.unshift(current)
    current = current.parent ? lineById(lines, current.parent) : null
  }
  return path
}

/** A line's place for people: its short names from the engine down, "SDXL › Illustrious". */
export function lineTitle(lines: readonly EngineLine[], id: string): string {
  const path = linePath(lines, id)
  return path.length ? path.map((line) => line.short).join(' › ') : id
}

/** The line an installed model of this family lineage belongs to on an engine (the preset its family selects); null for an unknown engine. */
export function lineOfModel(prompting: ImagePrompting, engine: string, lineage: readonly string[]): string | null {
  const entry = prompting[engine]
  return entry?.presets.length ? lineId(engine, presetFor(entry.presets, lineage).id) : null
}

/** Whether an installed model belongs to a line: its family selects the line's preset on the line's engine. */
export function modelOnLine(prompting: ImagePrompting, line: Pick<EngineLine, 'engine' | 'preset'>, option: Pick<ImageModelOption, 'lineage'>): boolean {
  return lineOfModel(prompting, line.engine, option.lineage) === lineId(line.engine, line.preset)
}

/** A line's installed models, in the catalog's order (the catalog must be the line's engine's). */
export function lineModels(prompting: ImagePrompting, line: Pick<EngineLine, 'engine' | 'preset'>, catalog: Pick<ImageModelCatalog, 'models'> | null | undefined): ImageModelOption[] {
  return (catalog?.models ?? []).filter((option) => modelOnLine(prompting, line, option))
}

/**
 * What an empty model choice runs on a line: the engine's default model when it is one of the line's, else the line's first
 * installed model; null when the line has none installed (an engine whose workflow has a default model then runs that).
 */
export function lineDefaultModel(prompting: ImagePrompting, line: Pick<EngineLine, 'engine' | 'preset'>, catalog: Pick<ImageModelCatalog, 'models' | 'defaultModel'> & { standardModel?: ImageModelCatalog['standardModel'] } | null | undefined): string | null {
  const models = lineModels(prompting, line, catalog)
  const fallback = catalog?.defaultModel
  if (fallback && models.some((option) => option.name === fallback)) return fallback
  // the engine's own line runs its standard model even before it is installed: the run fetches it, never another installed file
  if (fallback && line.preset === line.engine && catalog?.standardModel?.name === fallback && !catalog.standardModel.installed) return fallback
  return models[0]?.name ?? null
}

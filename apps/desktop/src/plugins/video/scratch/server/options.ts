import type { ImageModelOption } from '~/lib/image-inference/catalog'
import type { VideoEngine } from '~/lib/engines/types'
import type { ScratchCheckpoint, ScratchMode, ScratchMusicModel } from '../contracts/types'
import type { H3LoraFact } from '~/lib/h3/notes'
import type { CheckpointFacts } from '../domain/clip'
import { checkpointTask, taskWords } from '../domain/checkpoints'

/**
 * What Scratch offers beyond the modes: the installed MiniMax H3 checkpoints (models from Civitai or the Hub beside the modes'
 * own files), whether each mode adds a LoRA per task, and the installed MiniMax Music 3 checkpoints. Built from the engines'
 * model catalogs (the service's `videoOptions`/`musicOptions` and the take render use the same builders).
 */

const VIDEO_ENGINE = 'minimax-h3'
const MUSIC_ENGINE = 'minimax-music3'

/** A letter or digit cannot sit next to the keyword: file names join words with "_" and "-". */
const TURBO = /(?<![a-z0-9])(?:turbo|distill(?:ed)?|lightx2v|fasth3|[48][\s_-]*step)/i
const STEPS = /(?<![a-z0-9])(\d{1,3})[\s_-]*steps?(?![a-z])/i
const PRUNED = /(?<![a-z0-9])pruned(?![a-z0-9])/i
const FULL = /(?<![a-z0-9])(?:full|unpruned)[\s_-]*(?:model|weights|checkpoint|precision)(?![a-z0-9])/i

const baseName = (name: string) => name.split('/').pop() ?? name

/** The loader names the modes load themselves: those files are the modes', not checkpoints to choose. */
export function modeModelNames(engine: Pick<VideoEngine, 'modes'>): Set<string> {
  return new Set((engine.modes ?? []).flatMap((mode) => [mode.frames.model, mode.references.model]).filter(Boolean).map(baseName))
}

/** What a checkpoint choice is checked against, by mode id: whether each mode adds a LoRA per task, and its steps per task (a take's). */
export function modeFacts(engine: Pick<VideoEngine, 'modes'>): Pick<ScratchMode, 'id' | 'lora' | 'steps'>[] {
  return (engine.modes ?? []).map((mode) => ({
    id: mode.id, lora: { frames: Boolean(mode.frames.lora), references: Boolean(mode.references.lora) }, steps: { frames: mode.frames.steps.final, references: mode.references.steps.final },
  }))
}

/** What happens to a checkpoint of this format when it runs, as a note. */
function formatNote(option: Pick<ImageModelOption, 'converted'>, format: ScratchCheckpoint['format']): string {
  switch (format) {
    case 'bf16': case 'fp16': case 'fp8':
      return `${format}: runs as its INT8 ConvRot copy, made once (about half the size)${option.converted ? '; the copy is made' : ''}`
    case 'int8': return 'int8: runs as it is'
    case 'nvfp4': return 'nvfp4: needs an RTX 50-series GPU; it may not load here'
    default: return `${format}: runs as it is where ComfyUI can load it`
  }
}

/** The installed H3 models that are not a mode's own, as checkpoints to choose from (by title). */
export function buildCheckpoints(models: readonly (ImageModelOption & { sampling?: { steps?: number | null } | null })[], own: ReadonlySet<string>): ScratchCheckpoint[] {
  return models.filter((model) => !own.has(baseName(model.name))).map((model): ScratchCheckpoint => {
    const words = `${model.name} ${model.title}`
    const format = model.format ?? 'other'
    const turbo = TURBO.test(`${words} ${(model.tags ?? []).join(' ')}`)
    const named = STEPS.exec(words)
    const steps = model.sampling?.steps ?? (named && Number(named[1]) >= 1 && Number(named[1]) <= 100 ? Number(named[1]) : null)
    const task = checkpointTask(words)
    const notes = [
      formatNote(model, format),
      ...PRUNED.test(words) ? ['pruned'] : FULL.test(words) ? ['full weights'] : [],
      task ? `made for ${taskWords(task)}` : 'its page does not say which task it was made for',
      ...turbo ? [`a few-step merge: it runs at ${steps ?? 8} steps, never with a turbo LoRA or the Turbo mode on top`] : [],
    ]
    return { name: model.name, title: model.title, task, format, converted: model.converted === true, turbo, steps, nsfw: model.nsfw, notes }
  }).sort((a, b) => a.title.localeCompare(b.title))
}

/** The installed H3 checkpoints and each mode's LoRA flags (what a render checks the chosen checkpoint against). */
export async function checkpointFacts(): Promise<CheckpointFacts> {
  const [{ engineModelCatalog }, { engineRegistry }, { readCatalog }] = await Promise.all([import('~/server/image-inference/catalog'), import('~/lib/engines'), import('~/server/catalog/store')])
  const engine = engineRegistry(await readCatalog()).videoDeclaration(VIDEO_ENGINE)
  const catalog = await engineModelCatalog(VIDEO_ENGINE)
  return { checkpoints: buildCheckpoints(catalog.models, modeModelNames(engine)), modes: modeFacts(engine), loras: catalog.loras.map(loraFact) }
}

/** A LoRA option as its page's facts (strength range, recipe steps, warnings); the catalog adds those fields when the page has them. */
export function loraFact(lora: ImageModelOption): H3LoraFact {
  const strength = lora.strength && lora.strength.recommended != null && lora.strength.min != null && lora.strength.max != null
    ? { recommended: lora.strength.recommended, min: lora.strength.min, max: lora.strength.max, basis: lora.strength.basis } : null
  return { name: lora.name, title: lora.title, strength, steps: lora.recipeSteps ?? null, warnings: lora.warnings ?? [] }
}

/** The installed Music 3 checkpoints, the engine's own default, and its sampling and lengths. */
export async function musicChoices(): Promise<{ models: ScratchMusicModel[]; defaultModel: string | null; sampling: { steps: number; cfg: number }; seconds: { min: number; max: number; default: number } }> {
  const [{ engineModelCatalog }, { engineRegistry }, { readCatalog }] = await Promise.all([import('~/server/image-inference/catalog'), import('~/lib/engines'), import('~/server/catalog/store')])
  const engine = engineRegistry(await readCatalog()).audioDeclaration(MUSIC_ENGINE)
  const catalog = await engineModelCatalog(MUSIC_ENGINE)
  return {
    models: catalog.models.map((model) => ({ name: model.name, title: model.title, format: model.format ?? 'other', nsfw: model.nsfw })),
    defaultModel: catalog.defaultModel, sampling: { steps: engine.sampling.steps, cfg: engine.sampling.cfg }, seconds: { ...engine.seconds },
  }
}

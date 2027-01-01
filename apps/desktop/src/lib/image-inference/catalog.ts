import type { ImageEngine } from '~/lib/engines'
import type { ModelSizes } from '../../../../../infrastructure/weightroom/packages/core/src/sizes'
import type { ModelSampling } from '../../../../../infrastructure/weightroom/packages/core/src/sampling'
import { loraNames, type LoraStep } from './loras'

/**
 * What an engine can run on this machine: the installed models and LoRAs that
 * fit its weightroom target, as ComfyUI loader names with weightroom's family
 * (and its lineage, most specific first), title and trigger words. Built on
 * the server from weightroom (src/server/image-inference/catalog.ts).
 */
/** The precision a model's weights are stored in, as far as it is known (`modelFormat`); `other` is a precision the app has no word for (a GGUF quant). */
export type ModelFormat = 'int8' | 'fp8' | 'bf16' | 'fp16' | 'fp32' | 'int4' | 'nvfp4' | 'other'

const NAME_FORMATS: [ModelFormat, RegExp][] = [
  ['nvfp4', /(?:^|[^a-z0-9])nvfp4(?![a-z0-9])/],
  ['int4', /(?:^|[^a-z0-9])(?:int4|w4a8|a4w4|nf4)(?![a-z0-9])/],
  ['int8', /(?:^|[^a-z0-9])int8(?![a-z0-9])/],
  ['fp8', /(?:^|[^a-z0-9])(?:fp8|f8)(?![a-z0-9])/],
  ['bf16', /(?:^|[^a-z0-9])bf16(?![a-z0-9])/],
  ['fp16', /(?:^|[^a-z0-9])(?:fp16|f16)(?![a-z0-9])/],
  ['fp32', /(?:^|[^a-z0-9])(?:fp32|f32)(?![a-z0-9])/],
]

/**
 * The format of a model's weights: Weightroom's own precision for the record (normalized: 'bf16', 'fp8-e4m3fn', 'int8',
 * 'nf4', 'gguf:Q4_K_M'…) when it carries one, else the words of the file name (`int8`, `fp8`/`f8`, `bf16`, `fp16`/`f16`,
 * `fp32`, `int4`/`w4a8`/`a4w4`, `nvfp4`); null when neither says.
 */
export function modelFormat(precision: string | null | undefined, fileName: string): ModelFormat | null {
  const named = (text: string) => NAME_FORMATS.find(([, pattern]) => pattern.test(text.toLowerCase()))?.[0] ?? null
  const own = precision?.trim().toLowerCase()
  if (own) return named(own) ?? (own.startsWith('int8') ? 'int8' : own.startsWith('fp8') || own.startsWith('float8') ? 'fp8' : 'other')
  return named(fileName)
}

export type ImageModelOption = {
  /** weightroom's model id (its record, card and media). */
  id: string
  /** ComfyUI loader name: the model's weightroom link name in the engine's folder. */
  name: string
  /** weightroom's name and version, e.g. "Nova Anime XL · IL v19.0". */
  title: string
  family: string | null
  familyLabel: string | null
  /** The family and its ancestors, most specific first (noobai, illustrious, sdxl). */
  lineage: string[]
  /** Words that activate a LoRA, from its weightroom record. */
  triggerWords: string[]
  /** The tags of its source page (Civitai's "anime", "style", "base model"…), from its weightroom record, when known. */
  tags?: string[]
  nsfw: boolean
  /** When it entered the library (its Weightroom record's creation), ISO; pickers sort by it. */
  acquiredAt?: string
  /** The negative prompt and strength its Weightroom page recommends, when it gives any. */
  negativePrompt?: string | null
  strength?: { recommended: number | null; min: number | null; max: number | null; basis: string } | null
  /** The steps its own examples or the model assistant's recipe use, when known (the full recipe is resolved per run). */
  recipeSteps?: number | null
  /** The model assistant's warnings from its page ("the turbo LoRA hurts it"), verbatim. */
  warnings?: string[]
  /** The format of its weights (`modelFormat`); null when unknown. Absent on options that were not built from a record. */
  format?: ModelFormat | null
  /** A converted copy of it exists (a Weightroom variant made from it): runs that convert use the copy. */
  converted?: boolean
  /**
   * The checkpoint's prediction where its family has one (SDXL): 'v' for v-prediction, 'eps' for noise, null when unknown.
   * `predictionFrom` says whether Weightroom's record gave it or a guess from the file or version name did; `zsnr` is the record's
   * zero terminal SNR and `predictionKeys` whether the checkpoint's header carries the v-prediction keys (false: it lacks them).
   * Absent on options that were not built from a record (src/server/image-inference/catalog.ts `predictionFacts`).
   */
  prediction?: 'v' | 'eps' | null
  predictionFrom?: 'record' | 'name' | null
  zsnr?: boolean
  predictionKeys?: boolean | null
}

export type ImageModelCatalog = {
  engine: string
  models: ImageModelOption[]
  loras: ImageModelOption[]
  /** VAEs that fit the engine (engines with a VAE override; empty otherwise). */
  vaes: ImageModelOption[]
  /** The engine's standard VAE from the ComfyUI manifest, and whether weightroom has it. */
  standardVae: { name: string; title: string; installed: boolean } | null
  /** Installed text-encoder files that fit the engine's `text-encoder` role (empty for engines without one). */
  textEncoders?: ImageModelOption[]
  /**
   * What an empty model choice runs: the engine's standard model (its workflow's) when installed, else an installed one
   * (its preferred family first); the standard one only when nothing is installed.
   */
  defaultModel: string | null
  /**
   * The model the engine's workflow names, and whether weightroom has it (null for engines that always need a choice). Before it is
   * installed, `sizes` carries its family's sizes from Weightroom's table (`sizesFor`), so a session's first run on the engine can
   * size itself and then fetch it (src/server/image-runs/support.ts); once installed, its own record has them.
   */
  standardModel: { name: string; installed: boolean; sizes?: ModelSizes | null; sampling?: ModelSampling | null } | null
  /**
   * The steps the engine's own generate workflow declares (FLUX.1 [dev] and SDXL 28, Qwen-Image 40): what a generation runs
   * when nothing chosen sets steps (src/lib/image-inference/plan.ts `runSteps`); null when the workflow declares none.
   */
  defaultSteps?: number | null
  /** The same for the engine's edit workflow. */
  editSteps?: number | null
  /** Why the lists could not be read (weightroom down), or null. */
  error: string | null
  /**
   * Installed models/LoRAs/VAEs/text encoders hidden from `models`/`loras`/`vaes`/`textEncoders` by the workspace's NSFW setting
   * (src/lib/models-policy/policy.ts). A saved choice matching one of these is invalid, not missing.
   */
  blocked?: ImageModelOption[]
}

/** Models of the engine's preferred family first, then the rest in their order. */
/**
 * The installed option a name means: its exact name, else the one whose file name (without the engine's folder) or title
 * it is, ignoring case (a model's report names the file "Claymation-Style.safetensors" for "krea2/Claymation-Style.safetensors").
 */
export function installedNamed(options: readonly Pick<ImageModelOption, 'name' | 'title'>[], name: string): string | null {
  if (options.some((option) => option.name === name)) return name
  const wanted = name.trim().toLowerCase()
  const found = options.filter((option) => option.name.split('/').pop()!.toLowerCase() === wanted || option.title.toLowerCase() === wanted)
  return found.length === 1 ? found[0].name : null
}

/** Words of a name or title for loose matching: lower case, letters and digits only. */
const wordsOf = (text: string) => text.toLowerCase().replace(/\.(safetensors|ckpt|gguf|pt|pth|bin)$/, '').split(/[^a-z0-9]+/).filter(Boolean)

/**
 * The installed option a loose name means: the exact name, file or title (`installedNamed`), else the one whose title and
 * file share the most of the asked words (a word counts when one starts with the other, "v90s" finds "v9", or sits inside a joined word, "dark realism" finds "DarkRealism"), when it matches
 * all but at most one of them and no other matches as well. Null when nothing (or more than one) fits.
 */
export function closestInstalled(options: readonly Pick<ImageModelOption, 'name' | 'title'>[], text: string): string | null {
  const exact = installedNamed(options, text)
  if (exact) return exact
  const asked = wordsOf(text)
  if (!asked.length) return null
  const scored = options.map((option) => {
    const words = [...wordsOf(option.title), ...wordsOf(option.name.split('/').pop() ?? option.name)]
    const hits = asked.filter((word) => words.some((own) => own === word || (own.length >= 2 && word.startsWith(own)) || (word.length >= 2 && own.startsWith(word)) || (word.length >= 4 && own.includes(word)))).length
    return { name: option.name, hits }
  }).filter((item) => item.hits >= Math.max(1, asked.length - 1)).sort((a, b) => b.hits - a.hits)
  if (!scored.length || (scored[1] && scored[1].hits === scored[0]!.hits)) return null
  return scored[0]!.name
}

export function preferredModel(engine: Pick<ImageEngine, 'preferredFamily'>, models: readonly ImageModelOption[]): string | null {
  const preferred = engine.preferredFamily ? models.find((model) => model.lineage.includes(engine.preferredFamily!)) : undefined
  return (preferred ?? models[0])?.name ?? null
}

/**
 * Whether a LoRA was made for the chosen model's family: one family is within
 * the other (an Illustrious LoRA on a NoobAI checkpoint, a NoobAI LoRA on an
 * Illustrious one). Other LoRAs the engine accepts may still work, less reliably.
 */
export function loraMatchesModel(model: Pick<ImageModelOption, 'family' | 'lineage'> | null, lora: Pick<ImageModelOption, 'family' | 'lineage'>): boolean {
  if (!model?.family || !lora.family) return false
  return model.lineage.includes(lora.family) || lora.lineage.includes(model.family)
}

/** LoRAs made for the model's family first, then by family and title. */
export function sortLoras(model: Pick<ImageModelOption, 'family' | 'lineage'> | null, loras: readonly ImageModelOption[]): ImageModelOption[] {
  const rank = (lora: ImageModelOption) => (loraMatchesModel(model, lora) ? 0 : 1)
  return [...loras].sort((a, b) => rank(a) - rank(b) || (a.familyLabel ?? '').localeCompare(b.familyLabel ?? '') || a.title.localeCompare(b.title))
}

/** Saved names of a choice the catalog reports hidden by the workspace's NSFW setting (they need a new choice). */
export function hiddenChoices(choice: { model: string; loras: readonly LoraStep[]; vae: string | null; textEncoder?: string | null }, catalog: Pick<ImageModelCatalog, 'blocked'> | undefined): string[] {
  const blocked = new Set((catalog?.blocked ?? []).map((option) => option.name))
  return [choice.model, ...loraNames(choice.loras), choice.vae, choice.textEncoder].filter((name): name is string => Boolean(name && blocked.has(name)))
}

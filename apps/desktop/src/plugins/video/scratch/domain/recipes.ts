import { H3_FAST_EDGE, h3Canvas } from '~/lib/video/h3'
import type { H3RecipeChoice, H3RecipeId, ScratchVideo } from '../contracts/types'

/**
 * H3Test's precooked recipes: one button each, the whole MiniMax H3 setup behind it (mode, canvas, sound pass), so a shot is played
 * with in three clicks. What a recipe leaves to the user is its checkpoints and LoRAs (`H3RecipeChoice`); steps, sampler, scheduler
 * and shifts follow the mode and the speed rules (src/lib/video/h3-sampling.ts), never typed.
 */

export type H3TestRecipe = {
  id: H3RecipeId; label: string; hint: string
  /** One line of what it is: its steps, canvas and what it is for. */
  line: string
  /** The steps it samples, exactly: the recipe's own, whatever LoRAs are on it. */
  steps: number
  /** The H3 mode (catalog `engines[minimax-h3].modes`). */
  mode: string
  /** `fast`: the 1216 canvas (about 15% faster); `full`: 1344. */
  edge: 'fast' | 'full'
  sound: NonNullable<ScratchVideo['sound']>
  /** Starts with the first installed NSFW video LoRA when the user chose none. */
  nsfw: boolean
}

const SOUND = (pass: 'auto' | 'on' | 'off') => ({ pass, steps: 8, denoise: 0.7 })

/** Every MiniMax H3 mode as a recipe, fastest first. */
export const H3_TEST_RECIPES: readonly H3TestRecipe[] = [
  { id: 'fastest', label: 'Fastest', line: '4 steps · Fast canvas', steps: 4, hint: 'lightx2v\'s 4-step turbo LoRA on the Fast 1216 canvas, no sound pass: the quickest look at a shot.', mode: 'turbo-4', edge: 'fast', sound: SOUND('off'), nsfw: false },
  { id: 'turbo', label: 'Turbo', line: '8 steps · turbo LoRA', steps: 8, hint: 'lightx2v\'s 8-step turbo LoRA on the full canvas: fast, with jumpier motion and plainer sound.', mode: 'turbo', edge: 'full', sound: SOUND('auto'), nsfw: false },
  { id: 'turbo-nsfw', label: 'Turbo NSFW', line: '12 steps · NSFW LoRA', steps: 12, hint: 'The 8-step turbo at 0.55 over 12 steps with an NSFW LoRA, and the sound pass while a LoRA is on: concept LoRAs keep their look and the sound.', mode: 'turbo-nsfw', edge: 'full', sound: SOUND('auto'), nsfw: true },
  { id: 'fasth3', label: 'FastH3', line: '8 steps · distilled', steps: 8, hint: 'FastVideo\'s FastH3, a distilled first/last-frame model with sparse attention (references take the 8-step turbo LoRA).', mode: 'fast', edge: 'full', sound: SOUND('auto'), nsfw: false },
  { id: 'quality', label: 'Quality', line: '25 steps · full model', steps: 25, hint: 'The full MiniMax H3 models at their own 25 steps: the best motion and sound.', mode: 'quality', edge: 'full', sound: SOUND('auto'), nsfw: false },
  { id: 'quality-fp8', label: 'Quality FP8', line: '25 steps · FP8 weights', steps: 25, hint: 'The full models as scaled FP8 on the 4090\'s FP8 cores (needs the video engine\'s fp8_matrix_mult option).', mode: 'quality-fp8', edge: 'full', sound: SOUND('auto'), nsfw: false },
]

export const recipeOf = (id: H3RecipeId): H3TestRecipe => H3_TEST_RECIPES.find((recipe) => recipe.id === id)!

/** The LoRAs a recipe runs: the user's choice, else (Turbo NSFW) the first of `nsfw`, the installed NSFW video LoRAs; a strength of null follows the LoRA's page. */
export function recipeLoras(recipe: H3TestRecipe, choice: H3RecipeChoice | undefined, nsfw: readonly string[]): { name: string; strength: number | null }[] {
  if (choice?.loras) return choice.loras.map((lora) => ({ ...lora }))
  return recipe.nsfw && nsfw[0] ? [{ name: nsfw[0], strength: null }] : []
}

/**
 * The session's H3 settings as a recipe runs them: its mode, canvas (the same shape), sound pass, LoRAs and checkpoints; one take a
 * click. The sound pass runs only on a take with a LoRA (`auto`), and never while the top bar's switch has it off (the session's
 * `video.sound` pass `off`).
 */
export function recipeVideo(video: ScratchVideo, recipe: H3TestRecipe, choice: H3RecipeChoice | undefined, nsfw: readonly string[]): ScratchVideo {
  const size = video.aspect === 'custom' ? video.size : h3Canvas('auto', video.size, recipe.edge === 'fast' ? H3_FAST_EDGE : null)
  // the recipe's step count is the count (Fastest is 4): fixed, so the speed rules never raise it for a LoRA the user added
  return {
    ...video, mode: recipe.mode, edge: recipe.edge, size, steps: recipe.steps, sampler: null, scheduler: null, shift: null, attention: null, sparse: null,
    sound: video.sound?.pass === 'off' ? { ...recipe.sound, pass: 'off' } : { ...recipe.sound }, loras: recipeLoras(recipe, choice, nsfw), checkpoints: { frames: choice?.checkpoints?.frames ?? null, references: choice?.checkpoints?.references ?? null }, variations: 1,
  }
}

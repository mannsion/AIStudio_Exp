import { shortName, taskOfName } from './capability'
import type { H3Preset, H3Sampling, H3SparseSettings, H3Task } from './types'

/**
 * Presets are defaults, never rules: a full sampling setup for each checkpoint family, and a shot may
 * override any field. `effectiveSampling` is the one place a shot's sampling is resolved, so the prompt pane, the cost line, the
 * compiler and the render queue all see the same value. The rules a LoRA stack must keep are checks, not defaults (`presetProblems`).
 */

type Lora = H3Sampling['loras'][number]

/**
 * `BlockSparseAttention`'s own settings (the node's defaults), for a sparse override over a preset with none: only the fields it
 * names change. `verbose` is on: the run then says whether the sparse kernel ran or fell back to dense, and a take counts as sparse only then.
 */
export const DEFAULT_SPARSE: H3SparseSettings = { method: 'sol-attn', value: 1.3, start: 0.2, end: 1, sink: 'exact_kv_and_rows', denseBlocks: '', extraTokens: 256, minTokens: 12288, verbose: true }

/**
 * The sampling a shot with dialogue or a voice runs: speech needs 12 steps or more, and the samplers that
 * crackle (ancestral, SDE) and the `res_multistep` family come out harsher on the audio than `euler`.
 */
export const LINES_SAMPLING = { steps: 12, sampler: 'euler' } as const
/** The samplers that keep a line's audio clean: a shot that names one keeps it, the rest become `LINES_SAMPLING.sampler`. */
const LINE_SAMPLERS: readonly string[] = ['euler', 'heun']

/**
 * What the lines rule changes in a sampling: the steps raised to `LINES_SAMPLING.steps` at least and the sampler set to a line
 * sampler, each only when it is not one already; null when the sampling needs no change. The UI shows this as the lines override.
 */
export function linesOverride(sampling: Pick<H3Sampling, 'steps' | 'sampler'>): { steps: number; sampler: string } | null {
  const steps = Math.max(sampling.steps, LINES_SAMPLING.steps)
  const sampler = LINE_SAMPLERS.includes(sampling.sampler) ? sampling.sampler : LINES_SAMPLING.sampler
  return steps === sampling.steps && sampler === sampling.sampler ? null : { steps, sampler }
}

/** The fields of an object that are set (an override leaves a field out, or `undefined`, to keep the preset's). */
function defined<T extends object>(value: T | null | undefined): Partial<T> {
  return Object.fromEntries(Object.entries(value ?? {}).filter(([, field]) => field !== undefined)) as Partial<T>
}

/**
 * Several LoRA stacks as one, in order: a LoRA keeps the place of its first appearance and takes the strength (and stage) of its
 * last, so a later list can change what an earlier one added.
 */
export function mergeLoras(...lists: readonly (readonly Lora[])[]): Lora[] {
  const merged: Lora[] = []
  for (const lora of lists.flat()) {
    const at = merged.findIndex((item) => item.name === lora.name)
    if (at < 0) merged.push({ ...lora })
    else merged[at] = { ...merged[at]!, ...defined(lora), stage: lora.stage ?? merged[at]!.stage }
  }
  return merged
}

/**
 * The sampling a shot runs: the preset's for its task with the shot's overrides over it (`sparse` and `files` merged field by
 * field, `null` sparse meaning dense attention), and the LoRA stack the preset's, then the shot's own, then `extraLoras` (the ones
 * bound to the entities and looks the shot uses). With `options.lines` the lines rule (`linesOverride`) applies last.
 */
export function effectiveSampling(preset: H3Preset, task: H3Task, overrides: Partial<H3Sampling> = {}, extraLoras: readonly Lora[] = [], options: { lines?: boolean } = {}): H3Sampling {
  const base = preset[task]
  const { sparse, files, loras, ...rest } = overrides
  const sampling: H3Sampling = {
    ...base,
    ...defined(rest),
    sparse: sparse === undefined ? base.sparse : sparse === null ? null : { ...(base.sparse ?? DEFAULT_SPARSE), ...defined(sparse) },
    files: { ...base.files, ...defined(files) },
    loras: mergeLoras(base.loras, loras ?? [], extraLoras),
  }
  if (!options.lines) return sampling
  const lines = linesOverride(sampling)
  // steps or a sampler the user set stay
  return lines ? { ...sampling, ...sampling.fixed?.steps ? {} : { steps: lines.steps }, ...sampling.fixed?.sampler ? {} : { sampler: lines.sampler } } : sampling
}

/** A turbo or distillation LoRA, by its name (the 4- and 8-step speed LoRAs of every family). */
const TURBO_LORA = /turbo|distill|lightx2v|8step|4step/i
/** A checkpoint that is distilled or merged already: a second speed LoRA on it applies the speed-up twice and smears the picture. */
const DISTILLED_MODEL = /fasth3|turbo|distill|merge/i
const FASTH3 = /fasth3/i

/**
 * The rules a LoRA stack and a sparse setting keep, as plain sentences each with its fix (empty: they hold). Measured or stated by
 * the cards: never a turbo LoRA on a distilled checkpoint; a LoRA made for the other model (FL2V on
 * References, Ref2V on Frames) degrades the shot; VSA sparse attention is trained into FastH3's weights only.
 */
export function presetProblems(sampling: H3Sampling, task: H3Task): string[] {
  const problems: string[] = []
  const model = shortName(sampling.model)
  const distilled = DISTILLED_MODEL.test(sampling.model)
  for (const lora of sampling.loras) {
    const name = shortName(lora.name)
    if (distilled && TURBO_LORA.test(lora.name)) {
      problems.push(`Never stack a turbo LoRA on a distilled checkpoint: "${name}" would run on "${model}", which is distilled already. Remove the LoRA, or use the base checkpoint.`)
    }
    const made = taskOfName(lora.name)
    if (made && made !== task) {
      problems.push(`"${name}" is made for the other model: it is a ${made === 'frames' ? 'first/last-frame' : 'reference'} LoRA, and this shot runs on ${task === 'frames' ? 'Frames' : 'References'}. Pick a LoRA for this model, or switch the shot.`)
    }
  }
  if (sampling.sparse?.method === 'vsa' && !FASTH3.test(sampling.model)) {
    problems.push(`VSA sparse attention is trained into FastH3's weights, and "${model}" is not FastH3: on it the picture can only degrade. Use a FastH3 checkpoint, or Sol-Attn, SLA or Veda.`)
  }
  return problems
}

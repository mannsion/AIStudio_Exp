import type { LoraMergeMethodId, MergeMethodId } from '../../contracts/merge'

/**
 * The merge methods, identical in id, inputs and parameters to the Python registry (`merging/methods.py` in the
 * `model_merge` node pack). α is the per-key value of the weight matrix; "anchor" is the base when the method needs one, else
 * the first input. An α of 0 returns the anchor unchanged for every method except `rotate`.
 */

export type MergeMethodGroup = 'blend' | 'difference' | 'consensus' | 'average' | 'structure'
export type MergeParamSpec = {
  name: string
  label: string
  kind: 'number' | 'boolean'
  default: number | boolean
  min?: number
  max?: number
  step?: number
  hint: string
}
export type MergeMethodSpec<Id extends string = MergeMethodId> = {
  id: Id
  group: MergeMethodGroup
  label: string
  description: string
  /** what α means for this method */
  alphaLabel: string
  alphaDefault: number
  /** the range an α slider offers */
  alphaRange: { min: number; max: number }
  /** how many inputs besides the base (a method with a base takes the base on top of these) */
  inputs: { min: number; max: number }
  needsBase: boolean
  /** noticeably slower than the rest */
  slow?: boolean
  params: MergeParamSpec[]
}

export const MERGE_METHOD_GROUPS: { id: MergeMethodGroup; label: string; hint: string }[] = [
  { id: 'blend', label: 'Blend', hint: 'Two models mixed into one, at any ratio.' },
  { id: 'difference', label: 'Difference', hint: 'Add what B learned beyond a base C to A.' },
  { id: 'consensus', label: 'Consensus', hint: 'Combine what several fine-tunes changed from one base, keeping what they agree on.' },
  { id: 'average', label: 'Average', hint: 'Many models averaged together.' },
  { id: 'structure', label: 'Structure', hint: 'Align one model to another before blending.' },
]

const number = (name: string, label: string, def: number, min: number, max: number, step: number, hint: string): MergeParamSpec => ({ name, label, kind: 'number', default: def, min, max, step, hint })
const flag = (name: string, label: string, def: boolean, hint: string): MergeParamSpec => ({ name, label, kind: 'boolean', default: def, hint })
const blendRange = { min: 0, max: 1 }
const strengthRange = { min: 0, max: 2 }

const spec = (value: MergeMethodSpec): MergeMethodSpec => value

export const MERGE_METHODS: Record<MergeMethodId, MergeMethodSpec> = {
  weighted_sum: spec({
    id: 'weighted_sum', group: 'blend', label: 'Weighted sum', description: 'A straight mix: A plus α of the way to B. The classic merge.',
    alphaLabel: 'Share of B', alphaDefault: 0.5, alphaRange: blendRange, inputs: { min: 2, max: 2 }, needsBase: false, params: [],
  }),
  slerp: spec({
    id: 'slerp', group: 'blend', label: 'Spherical (SLERP)', description: 'Mixes along the arc between A and B instead of the straight line, which keeps the weights\' size steadier at the middle.',
    alphaLabel: 'Position from A to B', alphaDefault: 0.5, alphaRange: blendRange, inputs: { min: 2, max: 2 }, needsBase: false, params: [],
  }),
  geometric_sum: spec({
    id: 'geometric_sum', group: 'blend', label: 'Geometric', description: 'Mixes the magnitudes geometrically and keeps the sign; weights that disagree shrink toward zero.',
    alphaLabel: 'Share of B', alphaDefault: 0.5, alphaRange: blendRange, inputs: { min: 2, max: 2 }, needsBase: false, params: [],
  }),
  add_cosine_a: spec({
    id: 'add_cosine_a', group: 'blend', label: 'Cosine, keep A', description: 'Blends by how alike A and B are, keeping A where they differ most.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: blendRange, inputs: { min: 2, max: 2 }, needsBase: false, params: [],
  }),
  add_cosine_b: spec({
    id: 'add_cosine_b', group: 'blend', label: 'Cosine, toward B', description: 'Blends by how alike A and B are, leaning toward B where they differ most.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: blendRange, inputs: { min: 2, max: 2 }, needsBase: false, params: [],
  }),
  crossover: spec({
    id: 'crossover', group: 'blend', label: 'Frequency crossover', description: 'Takes the broad (low-frequency) structure from one model and the fine (high-frequency) detail from the other.',
    alphaLabel: 'Share of B', alphaDefault: 0.5, alphaRange: blendRange, inputs: { min: 2, max: 2 }, needsBase: false,
    params: [number('tilt', 'Tilt', 0, -1, 1, 0.05, 'Moves the split between broad structure and detail: negative leans to A\'s structure, positive to B\'s.')],
  }),
  tensor_sum: spec({
    id: 'tensor_sum', group: 'blend', label: 'Region copy', description: 'Copies a slice of each weight from B into A instead of mixing everything.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: blendRange, inputs: { min: 2, max: 2 }, needsBase: false,
    params: [
      number('width', 'Width', 0.5, 0, 1, 0.05, 'How much of each weight is taken from B.'),
      number('offset', 'Offset', 0, 0, 1, 0.05, 'Where in each weight the copied slice starts.'),
    ],
  }),
  top_k_tensor_sum: spec({
    id: 'top_k_tensor_sum', group: 'blend', label: 'Top-k copy', description: 'Like region copy, but the slice is chosen by size: B\'s largest weights replace A\'s.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: blendRange, inputs: { min: 2, max: 2 }, needsBase: false,
    params: [
      number('width', 'Width', 1, 0, 1, 0.05, 'How much of each weight is taken from B.'),
      number('offset', 'Offset', 0, 0, 1, 0.05, 'Where in the ranking the copied part starts.'),
    ],
  }),
  rotate: spec({
    id: 'rotate', group: 'structure', label: 'Rotate (align A to B)', description: 'Rotates A\'s weights to line up with B\'s before blending, so unrelated fine-tunes mix more cleanly. Slow.',
    alphaLabel: 'Blend after alignment', alphaDefault: 0, alphaRange: blendRange, inputs: { min: 2, max: 2 }, needsBase: false, slow: true,
    params: [
      number('alignment', 'Alignment', 1, 0, 1, 0.05, 'How far A is rotated toward B\'s orientation.'),
      number('centralization', 'Centralization', 1, 0, 1, 0.05, 'How much the weights are centered before aligning.'),
    ],
  }),
  n_average: spec({
    id: 'n_average', group: 'average', label: 'Average', description: 'The weighted average of all inputs; each input\'s weight says how much it counts.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: blendRange, inputs: { min: 2, max: 8 }, needsBase: false, params: [],
  }),
  geometric_median: spec({
    id: 'geometric_median', group: 'average', label: 'Geometric median', description: 'The point closest to all inputs together; one odd model pulls it far less than it pulls an average.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: blendRange, inputs: { min: 3, max: 8 }, needsBase: false,
    params: [
      number('eps', 'Epsilon', 1e-6, 1e-12, 1e-2, 1e-6, 'Smallest distance counted, to avoid dividing by zero.'),
      number('maxiter', 'Iterations', 100, 1, 1000, 1, 'Most refinement steps per weight.'),
    ],
  }),
  add_difference: spec({
    id: 'add_difference', group: 'difference', label: 'Add difference', description: 'A + α·(B − C): adds what B learned beyond the base C onto A.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 2, max: 2 }, needsBase: true, params: [],
  }),
  train_difference: spec({
    id: 'train_difference', group: 'difference', label: 'Train difference', description: 'Add difference, but scaled by how much A already moved from the base, so it adds only what A has not learned.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 2, max: 2 }, needsBase: true, params: [],
  }),
  add_opposite: spec({
    id: 'add_opposite', group: 'difference', label: 'Add opposite', description: 'Adds B\'s change from the base only where it points the opposite way to A\'s.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 2, max: 2 }, needsBase: true, params: [],
  }),
  clamped_add_opposite: spec({
    id: 'clamped_add_opposite', group: 'difference', label: 'Add opposite (strict)', description: 'Add opposite, clamped so A can never be pushed past the base.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 2, max: 2 }, needsBase: true, params: [],
  }),
  add_perpendicular: spec({
    id: 'add_perpendicular', group: 'difference', label: 'Add perpendicular', description: 'Adds only the part of B\'s change that is unrelated to A\'s change, so the two do not fight.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 2, max: 2 }, needsBase: true, params: [],
  }),
  multiply_quotient: spec({
    id: 'multiply_quotient', group: 'difference', label: 'Multiply quotient', description: 'Scales A by how much B changed from the base, multiplicatively instead of additively.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 2, max: 2 }, needsBase: true, params: [],
  }),
  task_arithmetic: spec({
    id: 'task_arithmetic', group: 'consensus', label: 'Task arithmetic', description: 'Base + λ·(the weighted sum of each model\'s change from the base). The plain way to stack fine-tunes.',
    alphaLabel: 'Strength λ', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 1, max: 8 }, needsBase: true, params: [],
  }),
  ties: spec({
    id: 'ties', group: 'consensus', label: 'TIES', description: 'Keeps only each model\'s biggest changes, settles disagreements in sign by vote, and averages what agrees.',
    alphaLabel: 'Strength λ', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 2, max: 8 }, needsBase: true,
    params: [
      number('k', 'Keep top', 0.2, 0, 1, 0.05, 'The share of each model\'s changes kept, by size.'),
      flag('vote_sgn', 'Vote by magnitude', false, 'Elect the sign by the summed size of the changes instead of the summed values.'),
      flag('apply_stock', 'Stock average', false, 'Average what agrees with the Model Stock rule instead of the mean.'),
      flag('apply_median', 'Median', false, 'Take the median of what agrees instead of the mean.'),
    ],
  }),
  dare: spec({
    id: 'dare', group: 'consensus', label: 'DARE', description: 'Randomly drops most of each model\'s changes and scales the rest up, which often keeps the model\'s skill with far less interference.',
    alphaLabel: 'Strength λ', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 1, max: 8 }, needsBase: true,
    params: [
      number('probability', 'Drop probability', 0.9, 0, 0.99, 0.01, 'The share of changes dropped.'),
      flag('rescale', 'Rescale', true, 'Scale the kept changes by 1/(1 − probability) so the total stays about the same.'),
      flag('ties', 'Sign election', true, 'Settle sign disagreements by vote, as TIES does.'),
      number('k', 'Keep top', 1, 0, 1, 0.05, 'With sign election: the share of changes kept by size first.'),
    ],
  }),
  della: spec({
    id: 'della', group: 'consensus', label: 'DELLA', description: 'DARE that drops the small changes more often than the big ones.',
    alphaLabel: 'Strength λ', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 1, max: 8 }, needsBase: true,
    params: [
      number('probability', 'Drop probability', 0.9, 0, 0.99, 0.01, 'The average share of changes dropped.'),
      number('della_eps', 'Rank spread', 0.1, 0, 1, 0.01, 'How much more often the smallest changes are dropped than the biggest.'),
      flag('rescale', 'Rescale', true, 'Scale the kept changes so the total stays about the same.'),
      flag('ties', 'Sign election', true, 'Settle sign disagreements by vote, as TIES does.'),
      number('k', 'Keep top', 1, 0, 1, 0.05, 'With sign election: the share of changes kept by size first.'),
    ],
  }),
  breadcrumbs: spec({
    id: 'breadcrumbs', group: 'consensus', label: 'Breadcrumbs', description: 'Drops both the tiniest changes (noise) and the very biggest (outliers) of each model and keeps the band between.',
    alphaLabel: 'Strength λ', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 1, max: 8 }, needsBase: true,
    params: [
      number('density', 'Density', 0.9, 0, 1, 0.01, 'The share of changes kept, by size, before the outliers go.'),
      number('gamma', 'Outlier cut', 0.01, 0, 0.5, 0.005, 'The share of the biggest changes dropped as outliers.'),
    ],
  }),
  model_stock: spec({
    id: 'model_stock', group: 'consensus', label: 'Model Stock', description: 'Averages the fine-tunes toward the base by a factor worked out from how much their changes agree.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 2, max: 8 }, needsBase: true,
    params: [number('cos_eps', 'Cosine epsilon', 1e-6, 1e-12, 1e-2, 1e-6, 'Smallest norm counted, to avoid dividing by zero.')],
  }),
}

/** The methods that merge LoRAs (kind lora). `concat` stacks the factors exactly; the rest combine each module's full change. */
export const LORA_MERGE_METHODS: Record<LoraMergeMethodId, MergeMethodSpec<LoraMergeMethodId>> = {
  concat: {
    id: 'concat', group: 'average', label: 'Concatenate', description: 'Stacks the LoRAs\' factors side by side: exact, and the rank is the sum of the ranks. Plain LoRAs only.',
    alphaLabel: 'Strength', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 2, max: 8 }, needsBase: false, params: [],
  },
  sum: {
    id: 'sum', group: 'consensus', label: 'Sum', description: 'Adds the LoRAs\' changes (task arithmetic on zero), refactored to the chosen rank.',
    alphaLabel: 'Strength λ', alphaDefault: 1, alphaRange: strengthRange, inputs: { min: 1, max: 8 }, needsBase: false, params: [],
  },
  task_arithmetic: { ...MERGE_METHODS.task_arithmetic, needsBase: false } as MergeMethodSpec<LoraMergeMethodId>,
  ties: { ...MERGE_METHODS.ties, needsBase: false } as MergeMethodSpec<LoraMergeMethodId>,
  dare: { ...MERGE_METHODS.dare, needsBase: false } as MergeMethodSpec<LoraMergeMethodId>,
  della: { ...MERGE_METHODS.della, needsBase: false } as MergeMethodSpec<LoraMergeMethodId>,
  breadcrumbs: { ...MERGE_METHODS.breadcrumbs, needsBase: false } as MergeMethodSpec<LoraMergeMethodId>,
}

/** The default value of every parameter of a method. */
export function methodDefaults(id: MergeMethodId | LoraMergeMethodId): Record<string, number | boolean> {
  const method = (MERGE_METHODS as Record<string, MergeMethodSpec<string>>)[id] ?? (LORA_MERGE_METHODS as Record<string, MergeMethodSpec<string>>)[id]
  return Object.fromEntries((method?.params ?? []).map((param) => [param.name, param.default]))
}

/** The method spec behind an id of either catalog. */
export const methodSpec = (id: string): MergeMethodSpec<string> | null =>
  (MERGE_METHODS as Record<string, MergeMethodSpec<string>>)[id] ?? (LORA_MERGE_METHODS as Record<string, MergeMethodSpec<string>>)[id] ?? null

/** What is wrong with a method's parameter values, in plain words (unknown names, wrong types, out of range). */
export function paramProblems(id: string, params: Record<string, number | boolean>): string[] {
  const method = methodSpec(id)
  if (!method) return [`Unknown method ${id}.`]
  const problems: string[] = []
  for (const [name, value] of Object.entries(params)) {
    const param = method.params.find((item) => item.name === name)
    if (!param) { problems.push(`${method.label} has no setting called ${name}.`); continue }
    if (param.kind === 'boolean') { if (typeof value !== 'boolean') problems.push(`${param.label} must be on or off.`); continue }
    if (typeof value !== 'number' || !Number.isFinite(value)) { problems.push(`${param.label} must be a number.`); continue }
    if (param.min !== undefined && value < param.min) problems.push(`${param.label} must be at least ${param.min}.`)
    if (param.max !== undefined && value > param.max) problems.push(`${param.label} must be at most ${param.max}.`)
  }
  return problems
}

import type { Json, StageId } from '../contracts/types'

/**
 * Each stage's settings as data: what the client's form shows and what the server checks before a run is queued. A setting is
 * shipped only when the stage's op really reads it (`op` names the op's own param). Pure: no imports beyond the contracts.
 *
 * The generation stages (design, views, sculpt) own their entries: their module calls `registerStageParams` with its specs, and
 * the server and the client's form both import that module before they read `stageParams`.
 */

interface ParamBase {
  /** The key in a run's `params`. */
  name: string
  label: string
  /** One sentence under the control: what it changes. */
  help: string
  /** The op's own param name, when the stage hands it to an anatomy op (else the stage reads it itself). */
  op?: string
}

export type ParamSpec =
  | ParamBase & { type: 'boolean'; default: boolean }
  | ParamBase & { type: 'number'; default: number; min: number; max: number; step?: number }
  /**
   * A colour; with `automatic` (the label of the automatic choice, "From the paint") it may also be empty, its default: the op is
   * then not sent it and works the colour out itself.
   */
  | ParamBase & { type: 'color'; default: string; automatic?: string }
  | ParamBase & { type: 'text'; default: string; maxLength: number }
  | ParamBase & { type: 'choice'; default: string; choices: readonly { value: string; label: string }[] }

const GROW_PARAMS: Partial<Record<StageId, readonly ParamSpec[]>> = {
  skeleton: [
    { name: 'symmetry', op: 'symmetric', type: 'boolean', default: true, label: 'Same lengths on both sides', help: 'Left and right bones share their lengths unless the sculpt measurably differs.' },
    {
      name: 'build', op: 'sex', type: 'choice', default: 'auto', label: 'Body build', help: 'The body the skeleton is fitted from: read from the sculpt, or set.',
      choices: [{ value: 'auto', label: 'Read from the sculpt' }, { value: 'female', label: 'Female' }, { value: 'male', label: 'Male' }],
    },
  ],
  flesh: [
    { name: 'fairness', op: 'fairness', type: 'number', default: 0.5, min: 0, max: 1, step: 0.05, label: 'Boundary smoothness', help: 'How strongly the body boundary is kept smooth against small bumps in the sculpt.' },
    { name: 'symmetry', op: 'symmetry', type: 'number', default: 0.5, min: 0, max: 1, step: 0.05, label: 'Boundary symmetry', help: 'How strongly the left and right sides of the body boundary are held to mirror each other.' },
    { name: 'bodyFat', op: 'bodyFat', type: 'number', default: 0.5, min: 0, max: 1, step: 0.05, label: 'Body fat', help: 'How much of the space inside the body boundary is fat rather than muscle.' },
    { name: 'muscle', op: 'muscle', type: 'number', default: 0.5, min: 0, max: 1, step: 0.05, label: 'Muscle', help: 'How large the muscles are grown before they are fitted to the body boundary.' },
  ],
  skin: [
    { name: 'detail', op: 'detail', type: 'boolean', default: true, label: 'Fine detail', help: 'Also make a finer skin that takes the sculpt\'s small detail where it is trusted.' },
  ],
  paint: [
    { name: 'tone', op: 'tone', type: 'color', default: '#d2a68c', label: 'Skin tone', help: 'The colour the skin takes where no view shows it, and everywhere when there are no views.' },
    { name: 'hairTone', op: 'hairTone', type: 'color', default: '#3b2a20', label: 'Hair colour', help: 'The colour the hair takes where no view shows it, and everywhere when there are no views.' },
    { name: 'aiDelight', type: 'boolean', default: true, label: 'AI delight views (StableDelight)', help: 'Runs StableDelight on the views and portrait before baking the albedo to strip baked highlights and cast shadows cleanly while keeping skin detail intact.' },
    { name: 'delight', op: 'delight', type: 'number', default: 0.4, min: 0, max: 1, step: 0.05, label: 'Remove baked light', help: 'How much additional mathematical light flattening is applied during baking. 0 keeps the views as passed in.' },
  ],
  rig: [
    { name: 'irisColor', op: 'irisColor', type: 'color', default: '', automatic: 'From the paint', label: 'Eye colour', help: 'The colour of the irises. From the paint: the colours the paint measured on the eyes, else a default brown.' },
    { name: 'clips', op: 'clips', type: 'boolean', default: true, label: 'Test motion', help: 'Add short test clips to the file to check how the rig moves.' },
  ],
}

const registered: Partial<Record<StageId, readonly ParamSpec[]>> = {}
/** What a stage needs of its settings together (Motion: words or a video, not both): the words of what is wrong, or null. */
const validators: Partial<Record<StageId, (params: Record<string, Json>) => string | null>> = {}

/**
 * A generation stage's settings, registered by the module that owns them (a later call for the same stage replaces it). `validate`
 * judges the settings as a whole once each is right on its own.
 */
export function registerStageParams(stage: StageId, specs: readonly ParamSpec[], validate?: (params: Record<string, Json>) => string | null) {
  if (GROW_PARAMS[stage]) throw new Error(`The ${stage} stage's settings are defined here.`)
  const names = new Set<string>()
  for (const spec of specs) {
    if (names.has(spec.name)) throw new Error(`Duplicate setting ${spec.name} for the ${stage} stage.`)
    names.add(spec.name)
  }
  registered[stage] = specs
  if (validate) validators[stage] = validate
  else delete validators[stage]
}

/** A stage's settings, in the order the form shows them. */
export function stageParams(stage: StageId): readonly ParamSpec[] {
  return GROW_PARAMS[stage] ?? registered[stage] ?? []
}

const HEX = /^#[0-9a-f]{6}$/i

function checkOne(spec: ParamSpec, value: Json): string | null {
  switch (spec.type) {
    case 'boolean':
      return typeof value === 'boolean' ? null : `${spec.label} must be on or off.`
    case 'number':
      if (typeof value !== 'number' || !Number.isFinite(value)) return `${spec.label} must be a number.`
      return value < spec.min || value > spec.max ? `${spec.label} must be between ${spec.min} and ${spec.max}.` : null
    case 'color':
      if (spec.automatic && value === '') return null
      return typeof value === 'string' && HEX.test(value) ? null : `${spec.label} must be a colour like #a1b2c3${spec.automatic ? `, or empty for ${spec.automatic.toLowerCase()}` : ''}.`
    case 'text':
      return typeof value !== 'string' ? `${spec.label} must be text.` : value.length > spec.maxLength ? `${spec.label} is longer than ${spec.maxLength} characters.` : null
    case 'choice':
      return typeof value === 'string' && spec.choices.some((choice) => choice.value === value) ? null : `${spec.label} must be one of ${spec.choices.map((choice) => choice.label).join(', ')}.`
  }
}

export type ParamsCheck = { ok: true; params: Record<string, Json> } | { ok: false; errors: string[] }

/** The run's params with every missing setting at its default, or what is wrong with them (an unknown name is wrong). */
export function checkParams(stage: StageId, input: Record<string, Json> = {}): ParamsCheck {
  const specs = stageParams(stage)
  const errors: string[] = []
  const params: Record<string, Json> = {}
  for (const name of Object.keys(input)) if (!specs.some((spec) => spec.name === name)) errors.push(`The ${stage} stage has no setting called ${name}.`)
  for (const spec of specs) {
    const value = Object.hasOwn(input, spec.name) ? input[spec.name] : spec.default
    const problem = checkOne(spec, value)
    if (problem) errors.push(problem)
    else params[spec.name] = spec.type === 'color' ? (value as string).toLowerCase() : value
  }
  const whole = errors.length ? null : validators[stage]?.(params) ?? null
  if (whole) errors.push(whole)
  return errors.length ? { ok: false, errors } : { ok: true, params }
}

/**
 * Remembered settings with those the stage no longer has left out (a setting can be removed between versions; the form cannot
 * show or reset one it does not know, and the runner refuses an unknown name).
 */
export function knownParams(stage: StageId, values: Record<string, Json>): Record<string, Json> {
  const names = new Set(stageParams(stage).map((spec) => spec.name))
  const kept = Object.entries(values).filter(([name]) => names.has(name))
  return kept.length === Object.keys(values).length ? values : Object.fromEntries(kept)
}

/** The params as the stage's op reads them: by the op's own names, only the settings it reads. */
export function opParams(stage: StageId, params: Record<string, Json>): Record<string, Json> {
  const out: Record<string, Json> = {}
  for (const spec of stageParams(stage)) {
    if (!spec.op || !Object.hasOwn(params, spec.name)) continue
    // an automatic colour left empty is not sent: the op works it out
    if (spec.type === 'color' && spec.automatic && params[spec.name] === '') continue
    out[spec.op] = params[spec.name]
  }
  return out
}

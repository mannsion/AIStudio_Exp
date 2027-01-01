/**
 * What the model assistant learned about one model (docs/compatibility.md §9). Types only: the
 * assistant package writes a `ModelProfile`, the library stores it on the record
 * (`ModelRecord.profile`, `ModelRecord.learning`) and the server derives the resolved views
 * (sampling, sizes) from it. Every field carries the quotes it was read from, checked against the
 * text the assistant was given before the profile is kept.
 */

import type { SamplingRecipe } from './sampling.ts'
import type { SizePair } from './sizes.ts'

/** A page the assistant read and a verbatim quote from it. */
export type Evidence = { url: string; quote: string }

/** One learned value and where it comes from. */
export type ProfileField<T> = { value: T; evidence: Evidence[] }

export type ModelProfile = {
  schema: 1
  /** the assistant model id that wrote it */
  model: string
  /** ISO time */
  at: string
  /** hash of what it read (page fetchedAt + files + header claims), to know when to learn again */
  inputs: string
  /** one or two plain sentences about what the model is */
  summary?: string
  recipe?: ProfileField<SamplingRecipe>
  sizes?: ProfileField<{ native: SizePair; sizes: SizePair[] }>
  triggerWords?: ProfileField<string[]>
  promptStyle?: ProfileField<'tags' | 'phrases' | 'prose'>
  negative?: ProfileField<string>
  loraStrength?: ProfileField<{ min: number | null; max: number | null; recommended: number | null }>
  /** e.g. "Qwen-Image 2.1, merged with Viggle turbo v0.2.1 (0.75) and v0.1 (0.15)" */
  derivedFrom?: ProfileField<string>
  /** e.g. "The turbo is already merged in: do not add a turbo LoRA" */
  warnings?: ProfileField<string>[]
}

/** Where learning stands for one record; `off` when the assistant is not configured. */
export type LearningState = {
  state: 'pending' | 'running' | 'done' | 'failed' | 'off'
  attempts: number
  /** ISO time of the last change */
  at: string
  error?: string
  /** the last failure cannot be fixed by retrying (a 400, no profile submitted); only an explicit re-learn tries again */
  permanent?: boolean
}

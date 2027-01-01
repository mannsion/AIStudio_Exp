import * as v from 'valibot'
import { agentIdSchema } from '~/lib/agents/validation'
import { createAgentUseSchema } from '~/lib/image-inference/config'
import { parseLineId } from '~/lib/image-inference/lines'
import { storedPictureSchema } from '~/lib/pictures/stored-schema'
import type { AppPolicies } from '~/lib/policies/schema'
import { list, text, positiveInteger } from '~/lib/validation/bounds'
import { FORGE_ENGINE } from '../domain/library'
import {
  FORGE_BLOCKS,
  type Feature, type Fingerprint, type ForgeDraft, type ForgeHunt, type ForgeLibrary, type ForgeRender, type ForgeRenderSummary, type ForgeSession,
  type Signature, type TraceHeader,
} from './types'

export const forgeIdSchema = agentIdSchema
const timestamp = v.pipe(v.number(), v.finite(), v.minValue(0))
const finite = v.pipe(v.number(), v.finite())
const count = v.pipe(v.number(), v.integer(), v.minValue(0))

/** The stored index of a session's renders (rebuildable from the renders). */
export type ForgeIndex = { schemaVersion: 1; kind: 'forge-index'; sessionId: string; renders: ForgeRenderSummary[] }

/**
 * Schemas for Model Studio's stored documents. With policies, text bounds apply (new and changed values); with null only
 * the stored format is checked, so lowering a policy never hides what is already saved.
 */
export function createForgeValidation(policies: AppPolicies | null) {
  const limits = policies?.validation
  const nameSchema = v.pipe(text(limits?.nameChars), v.trim(), v.minLength(1))
  const labelSchema = text(limits?.labelChars)
  const descriptionSchema = text(limits?.descriptionChars)
  const promptSchema = text(limits?.promptChars)
  const longText = text(limits?.longTextChars)
  const errorSchema = v.nullable(text(limits?.errorChars))
  const pathName = v.pipe(text(limits?.pathChars), v.minLength(1))
  const identifier = text(limits?.identifierChars)
  const tagSchema = text(limits?.tagChars)
  const tags = list(tagSchema, limits?.tagCount)
  const rackMax = policies?.studio.rackMax

  /** An engine line of the one engine Model Studio runs (Qwen-Image 2.1 and the lines under it). */
  const lineIdSchema = v.pipe(v.string(), v.check((value) => parseLineId(value)?.engine === FORGE_ENGINE, 'Model Studio runs Qwen-Image lines only.'))

  const setupSchema = v.strictObject({ model: text(limits?.pathChars), steps: v.nullable(positiveInteger), size: v.nullable(identifier), sampler: v.nullable(identifier), agent: v.optional(createAgentUseSchema(limits?.longTextChars)) })
  const setupPatchSchema = v.partial(setupSchema)

  const rackLoraSchema = v.strictObject({
    lora: pathName, sha256: v.pipe(v.string(), v.maxLength(128)), name: labelSchema, strength: finite, muted: v.boolean(),
    blocks: v.nullable(v.pipe(v.array(finite), v.length(FORGE_BLOCKS))),
    components: v.nullable(v.record(v.string(), v.array(count))),
  })
  const rackSchema = list(rackLoraSchema, rackMax)

  const componentRefSchema = v.strictObject({
    sha256: v.pipe(v.string(), v.maxLength(128)), block: v.union([v.pipe(v.number(), v.integer(), v.minValue(0)), v.literal('global')]), module: identifier, k: count,
  })
  const evidenceSchema = v.strictObject({
    inside: finite, outside: finite, specificity: finite, score: finite,
    rho: v.optional(finite), p: v.optional(finite), ablation: v.optional(finite),
  })
  const causalSchema = v.nullable(v.strictObject({ delta: finite, spread: finite, prompts: count }))
  const signatureSchema: v.GenericSchema<Signature> = v.strictObject({
    id: forgeIdSchema, name: nameSchema, feature: labelSchema,
    components: v.array(v.strictObject({ ref: componentRefSchema, scale: finite, evidence: evidenceSchema })),
    source: v.union([v.strictObject({ render: forgeIdSchema }), v.strictObject({ hunt: forgeIdSchema })]),
    causal: causalSchema, createdAt: timestamp,
  })

  const featureSchema: v.GenericSchema<Feature> = v.strictObject({
    id: forgeIdSchema, name: labelSchema, phrase: labelSchema, mask: v.nullable(forgeIdSchema), score: v.nullable(finite), note: longText,
  })

  const draftFormSchema = v.strictObject({
    name: v.pipe(text(limits?.nameChars)), description: descriptionSchema, triggers: tags, tags, strength: finite, examples: v.array(forgeIdSchema),
  })
  const draftSchema: v.GenericSchema<ForgeDraft> = v.strictObject({
    id: forgeIdSchema,
    parts: v.array(v.strictObject({ signature: forgeIdSchema, scale: finite })),
    extra: v.array(v.strictObject({ ref: componentRefSchema, scale: finite })),
    rank: v.nullable(positiveInteger),
    form: draftFormSchema,
    previews: v.array(forgeIdSchema),
    saved: v.nullable(v.strictObject({ record: v.string(), at: timestamp })),
    createdAt: timestamp, updatedAt: timestamp,
  })

  const exploreTrial = v.strictObject({
    key: v.string(), rack: v.array(v.strictObject({ sha256: v.string(), strength: finite })), renders: v.array(forgeIdSchema), score: v.nullable(finite),
  })
  const exploreBest = v.strictObject({
    render: forgeIdSchema, score: finite, trial: v.string(), rack: v.array(v.strictObject({ sha256: v.string(), name: v.string(), strength: finite })), seed: v.pipe(v.number(), v.integer(), v.minValue(0)), at: timestamp,
  })
  const exploreForged = v.strictObject({
    state: v.picklist(['running', 'done', 'failed']), draft: v.nullable(forgeIdSchema), coverage: finite,
    preview: v.nullable(forgeIdSchema), previewScore: v.nullable(finite), error: v.nullable(v.string()),
  })
  const exploreMine = v.strictObject({ source: v.string(), forge: v.boolean(), forged: v.optional(exploreForged) })
  const taskSchema = v.nullable(v.variant('kind', [
    v.strictObject({
      kind: v.literal('explore'), goal: promptSchema, budget: positiveInteger, trials: v.array(exploreTrial), pool: v.array(v.string()), startedAt: timestamp,
      mine: v.optional(exploreMine), best: v.optional(v.nullable(exploreBest)), startRack: v.optional(rackSchema),
    }),
    v.strictObject({ kind: v.literal('hunt'), hunt: forgeIdSchema, startedAt: timestamp }),
  ]))
  const statusSchema = v.nullable(v.strictObject({
    goal: text(limits?.instructionChars),
    steps: v.array(v.strictObject({ text: text(limits?.instructionChars), state: v.picklist(['todo', 'doing', 'done', 'skipped']) })),
    at: timestamp,
  }))
  const conceptSchema = v.strictObject({ prompt: promptSchema, negative: promptSchema })

  const sessionSchema: v.GenericSchema<unknown, ForgeSession> = v.strictObject({
    schemaVersion: v.literal(1), kind: v.literal('forge-session'),
    id: forgeIdSchema, name: nameSchema, line: v.string(), folder: v.nullable(forgeIdSchema),
    concept: conceptSchema, setup: setupSchema, rack: rackSchema,
    mode: v.picklist(['explore', 'dissect', 'trace', 'forge', 'hunt']),
    selected: v.nullable(forgeIdSchema),
    task: taskSchema, lastTask: taskSchema, status: statusSchema,
    signatures: v.array(signatureSchema), drafts: v.array(draftSchema),
    createdAt: timestamp, updatedAt: timestamp,
  })

  const parametersSchema = v.record(v.string(), v.union([
    v.string(), v.number(), v.boolean(), v.array(v.strictObject({ name: v.string(), strength: v.number() })),
  ]))
  const recipeSchema = v.strictObject({
    prompt: promptSchema, negative: promptSchema, seed: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER)),
    setup: setupSchema, rack: rackSchema, draft: v.optional(forgeIdSchema),
  })
  const renderSchema: v.GenericSchema<unknown, ForgeRender> = v.strictObject({
    schemaVersion: v.literal(1), id: forgeIdSchema, session: forgeIdSchema, recipe: recipeSchema, label: labelSchema,
    workflow: v.nullable(v.string()), parameters: parametersSchema,
    image: v.nullable(v.strictObject({ width: positiveInteger, height: positiveInteger })),
    status: v.picklist(['queued', 'running', 'complete', 'failed', 'cancelled']), error: errorSchema,
    scores: v.strictObject({ concept: v.nullable(finite), features: v.record(v.string(), finite) }),
    verdict: v.nullable(longText), features: v.array(featureSchema),
    trace: v.nullable(v.strictObject({ file: v.string(), bytes: count, at: timestamp })),
    tags: v.array(v.picklist(['explore', 'ablation', 'hunt', 'preview', 'manual'])),
    picture: v.optional(storedPictureSchema),
    createdAt: timestamp, finishedAt: v.nullable(timestamp),
  })

  const summarySchema: v.GenericSchema<unknown, ForgeRenderSummary> = v.strictObject({
    id: forgeIdSchema, label: labelSchema, status: v.picklist(['queued', 'running', 'complete', 'failed', 'cancelled']),
    image: v.nullable(v.strictObject({ width: positiveInteger, height: positiveInteger })),
    tags: v.array(v.picklist(['explore', 'ablation', 'hunt', 'preview', 'manual'])), createdAt: timestamp,
    concept: v.nullable(finite), traced: v.boolean(), features: count,
    loras: v.array(v.strictObject({ name: v.string(), strength: finite })),
    error: v.optional(v.nullable(v.string())),
  })
  const indexSchema: v.GenericSchema<unknown, ForgeIndex> = v.strictObject({
    schemaVersion: v.literal(1), kind: v.literal('forge-index'), sessionId: forgeIdSchema, renders: v.array(summarySchema),
  })

  const librarySchema: v.GenericSchema<unknown, ForgeLibrary> = v.strictObject({
    schemaVersion: v.literal(1), kind: v.literal('forge-library'),
    folders: v.array(v.strictObject({ id: forgeIdSchema, name: nameSchema, line: v.string(), parent: v.nullable(forgeIdSchema), createdAt: timestamp })),
    lines: v.record(v.string(), v.strictObject({ setup: setupPatchSchema })),
  })

  const huntSchema: v.GenericSchema<unknown, ForgeHunt> = v.strictObject({
    schemaVersion: v.literal(1), id: forgeIdSchema, trait: labelSchema, rubric: longText, phrase: labelSchema,
    prompts: v.array(promptSchema), heldOut: v.array(promptSchema), budget: positiveInteger, pool: v.array(v.string()), renders: v.array(forgeIdSchema),
    state: v.picklist(['running', 'analyzing', 'done', 'stopped', 'failed']),
    result: v.nullable(v.strictObject({
      signature: v.nullable(forgeIdSchema),
      components: v.array(v.strictObject({ ref: componentRefSchema, rho: finite, p: finite, effect: finite })),
      causal: causalSchema,
    })),
    error: errorSchema, createdAt: timestamp, updatedAt: timestamp,
  })

  const fingerprintSchema: v.GenericSchema<unknown, Fingerprint> = v.strictObject({
    schemaVersion: v.literal(1), sha256: v.pipe(v.string(), v.maxLength(128)), name: labelSchema,
    traits: v.array(v.strictObject({ feature: labelSchema, signature: forgeIdSchema, session: forgeIdSchema, components: count, score: finite, at: timestamp })),
    updatedAt: timestamp,
  })

  const traceHeaderSchema: v.GenericSchema<unknown, TraceHeader> = v.strictObject({
    version: v.literal(1),
    loras: v.array(v.strictObject({
      sha256: v.string(), name: v.string(), strength: finite,
      modules: v.array(v.strictObject({ name: v.string(), block: v.union([v.pipe(v.number(), v.integer(), v.minValue(0)), v.literal('global')]), rank: positiveInteger })),
    })),
    steps: positiveInteger, buckets: v.array(count), grid: v.tuple([positiveInteger, positiveInteger]), features: v.array(v.string()),
    arrays: v.array(v.strictObject({
      name: v.picklist(['push', 'inside', 'outside', 'spatial']), dtype: v.literal('f16'), shape: v.array(count), offset: count,
    })),
  })

  /** A new session: its name, an engine line, an optional folder and the concept it starts with. */
  const createSchema = v.strictObject({
    name: nameSchema, line: lineIdSchema, folder: v.optional(v.nullable(forgeIdSchema)), concept: v.optional(promptSchema),
  })

  return {
    nameSchema, lineIdSchema, conceptSchema, setupSchema, setupPatchSchema, rackLoraSchema, rackSchema, signatureSchema, draftSchema, draftFormSchema, taskSchema,
    sessionSchema, renderSchema, summarySchema, indexSchema, librarySchema, huntSchema, fingerprintSchema, traceHeaderSchema, createSchema,
    parseCreate: (value: unknown) => v.parse(createSchema, value),
    parseForgeSession: (value: unknown) => v.parse(sessionSchema, value),
    parseForgeRender: (value: unknown) => v.parse(renderSchema, value),
    parseForgeIndex: (value: unknown) => v.parse(indexSchema, value),
    parseForgeLibrary: (value: unknown) => v.parse(librarySchema, value),
    parseForgeHunt: (value: unknown) => v.parse(huntSchema, value),
    parseFingerprint: (value: unknown) => v.parse(fingerprintSchema, value),
    parseTraceHeader: (value: unknown) => v.parse(traceHeaderSchema, value),
  }
}

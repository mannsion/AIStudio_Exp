import { followLoraStrengths, type LoraStep } from '~/lib/image-inference/loras'
import { createRefineChoiceSchema } from '~/lib/image-inference/refine'
import { createFaceChoiceSchema } from '~/lib/image-inference/face'
import { storedPictureSchema } from '~/plugins/image-edit/make/contracts/picture'
import * as v from 'valibot'
import { agentIdSchema, createAgentValidation } from '~/lib/agents/validation'
import { createAgentSessionOverridesSchema } from '~/lib/agents/override-validation'
import { list, text, positiveInteger } from '~/lib/validation/bounds'
import type { AppPolicies } from '~/lib/policies/schema'
import type {
  ImageFolder, ImageJudgement, ImageLibrary, ImageSession, ImageSessionUpdate, KnowledgeEntry, LearnFeedback, ScopeConfig, ScratchImageMetadata, ScratchImageSummary,
  SessionKnowledge, SessionOverrides, SessionRule, SessionTask, SessionTaste,
} from '~/plugins/image-edit/make/contracts/types'

export const imageIdSchema = agentIdSchema
const timestamp = v.pipe(v.number(), v.finite(), v.minValue(0))
export const imageSeedSchema = v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER))

export function createImageValidation(policies: AppPolicies | null) {
const { agentMemorySchema, agentMessageSchema } = createAgentValidation(policies)
const limits = policies?.validation
const longText = text(limits?.longTextChars)
const sessionNameSchema = v.pipe(text(limits?.nameChars), v.trim(), v.minLength(1))
const imageTagsSchema = list(v.pipe(text(limits?.tagChars), v.trim(), v.minLength(1)), limits?.tagCount)
const imageLabelSchema = v.pipe(text(limits?.labelChars), v.trim(), v.minLength(1))
const imageDimensionSchema = policies ? v.pipe(positiveInteger, v.minValue(policies.images.dimensions.min), v.maxValue(policies.images.dimensions.max), v.check((value) => value % policies.images.dimensions.multiple === 0, `Sizes must be multiples of ${policies.images.dimensions.multiple}.`)) : positiveInteger
const imageStepsSchema = policies ? v.pipe(positiveInteger, v.minValue(policies.images.steps.min), v.maxValue(policies.images.steps.max)) : positiveInteger

const pathName = v.pipe(text(limits?.pathChars), v.minLength(1))
const phrase = v.pipe(text(limits?.pathChars), v.trim(), v.minLength(1))
const causeLine = v.pipe(text(limits?.longTextChars), v.trim(), v.minLength(1))

// A LoRA tree step: a base LoRA, or a merged group whose member shares sum to 1 (normalized by code before validation).
const loraStepSchema: v.GenericSchema<LoraStep> = v.variant('kind', [
  v.strictObject({ kind: v.literal('base'), name: pathName, strength: v.nullable(v.pipe(v.number(), v.finite())) }),
  v.strictObject({
    kind: v.literal('group'), strength: v.nullable(v.pipe(v.number(), v.finite())),
    members: v.pipe(v.array(v.strictObject({ name: pathName, share: v.pipe(v.number(), v.minValue(0), v.maxValue(1)) })), v.minLength(1)),
  }),
])
const knowledgeScopeSchema = v.strictObject({
  engine: v.nullable(pathName), families: list(pathName), subjects: list(pathName),
})
const knowledgeEntrySchema = v.strictObject({
  id: v.pipe(v.string(), v.minLength(1)),
  skill: v.pipe(text(limits?.labelChars), v.trim(), v.minLength(1)),
  scope: knowledgeScopeSchema,
  setup: v.nullable(v.strictObject({ model: v.nullable(pathName), loras: list(loraStepSchema, undefined) })),
  prompt: v.strictObject({ use: list(phrase), avoid: list(phrase) }),
  causes: list(causeLine),
  evidence: v.strictObject({
    score: v.pipe(v.number(), v.minValue(0), v.maxValue(10)), target: v.nullable(v.pipe(v.number(), v.minValue(0), v.maxValue(10))),
    attempts: v.pipe(v.number(), v.integer(), v.minValue(0)), image: v.nullable(pathName), note: v.nullable(causeLine),
  }),
  status: v.picklist(['learning', 'learned', 'untested']),
  updatedAt: timestamp,
})
const sessionKnowledgeSchema = v.strictObject({
  entries: list(knowledgeEntrySchema),
  revision: v.pipe(v.number(), v.integer(), v.minValue(0)),
  alignedAt: v.nullable(timestamp),
  previous: v.nullable(list(knowledgeEntrySchema)),
})

const sessionRuleSchema = v.strictObject({ id: v.pipe(v.string(), v.minLength(1)), text: v.pipe(text(limits?.longTextChars), v.trim(), v.minLength(1)) })
const sessionRulesSchema = list(sessionRuleSchema, undefined)

const score = v.pipe(v.number(), v.minValue(0), v.maxValue(10))
const taskAttemptSchema = v.strictObject({ score, image: pathName })
const taskSetupSchema = v.strictObject({
  key: v.string(), label: text(limits?.longTextChars), engine: pathName, model: v.nullable(pathName),
  images: v.pipe(v.number(), v.integer(), v.minValue(0)), best: score, mean: score, last: score, stale: v.pipe(v.number(), v.integer(), v.minValue(0)),
})
// fields added after a task shape was first saved are optional, so a task stored by an earlier version still reads
const taskProgress = { stale: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0)), 0), setups: v.optional(list(taskSetupSchema, undefined), []), keepSetup: v.optional(v.boolean()) }
const sessionTaskSchema = v.nullable(v.variant('kind', [
  v.strictObject({
    kind: v.literal('loop'), count: v.nullable(v.pipe(v.number(), v.integer(), v.minValue(1))), done: v.pipe(v.number(), v.integer(), v.minValue(0)),
    goal: v.pipe(text(limits?.longTextChars), v.trim(), v.minLength(1)), rate: v.boolean(),
    learn: v.optional(v.boolean(), false), subjects: v.optional(list(pathName), []),
    best: v.optional(v.nullable(taskAttemptSchema), null), last: v.optional(v.nullable(taskAttemptSchema), null), ...taskProgress,
    startedAt: timestamp,
  }),
  v.strictObject({
    kind: v.literal('learn'), skill: v.pipe(text(limits?.labelChars), v.trim(), v.minLength(1)),
    target: score, mode: v.picklist(['auto', 'manual']), scope: knowledgeScopeSchema,
    attempts: v.pipe(v.number(), v.integer(), v.minValue(0)),
    best: v.nullable(taskAttemptSchema),
    last: v.optional(v.nullable(taskAttemptSchema), null),
    awaiting: v.nullable(pathName), ...taskProgress, startedAt: timestamp,
  }),
  v.strictObject({
    kind: v.literal('loras'), goal: v.pipe(text(limits?.longTextChars), v.trim(), v.minLength(1)), prompt: v.pipe(longText, v.minLength(1)),
    seeds: list(v.pipe(v.number(), v.integer(), v.minValue(0))), keep: list(loraStepSchema, undefined), candidates: list(pathName, undefined),
    trials: list(v.strictObject({
      key: v.string(), label: text(limits?.longTextChars), loras: list(loraStepSchema, undefined), images: list(pathName, undefined),
      scores: list(score, undefined), mean: v.nullable(score), inert: v.optional(v.boolean()), skipped: v.optional(text(limits?.longTextChars)),
    }), undefined),
    count: v.nullable(v.pipe(v.number(), v.integer(), v.minValue(1))), done: v.pipe(v.number(), v.integer(), v.minValue(0)),
    best: v.optional(v.nullable(taskAttemptSchema), null), startedAt: timestamp,
  }),
]))

const tasteItemSchema = v.strictObject({
  id: pathName, label: text(limits?.labelChars), prompt: longText, setup: longText,
  score: v.nullable(score), at: timestamp,
})
const sessionTasteSchema = v.strictObject({
  kept: list(tasteItemSchema, undefined), yeeted: list(tasteItemSchema, undefined),
  reviews: v.pipe(v.number(), v.integer(), v.minValue(0)), reviewedAt: v.nullable(timestamp),
})

/** A scope's own size (`/config` → Size), overriding its model's native size. */
const sessionSizeSchema = v.strictObject({ width: imageDimensionSchema, height: imageDimensionSchema })

const sessionOverridesSchema = createAgentSessionOverridesSchema(limits?.instructionChars)

// ---- Scopes and the library (contracts/types.ts) ----
/** An image engine's registry id. */
const engineIdSchema = v.pipe(v.string(), v.regex(/^[a-z][a-z0-9.-]*$/))
/** The pin of a session made before sessions could change engine: read for migration only (its engine becomes `config.engine`). */
const sessionPinSchema = v.strictObject({ engine: engineIdSchema, preset: v.pipe(v.string(), v.regex(/^[a-z0-9][a-z0-9-]*$/)) })
const conceptSchema = v.pipe(text(limits?.descriptionChars), v.trim())
const folderNameSchema = v.pipe(text(limits?.nameChars), v.trim(), v.minLength(1))
const clipSkipValue = policies ? v.pipe(v.number(), v.integer(), v.minValue(policies.validation.clipSkip.min), v.maxValue(policies.validation.clipSkip.max)) : v.pipe(v.number(), v.integer(), v.minValue(1))
const refineValue = v.nullable(createRefineChoiceSchema(policies))
const faceValue = v.nullable(createFaceChoiceSchema(policies))
const modelChoiceEntries = {
  model: v.pipe(text(limits?.pathChars)),
  loras: list(loraStepSchema, undefined),
  // set once a stored strength 1 (the old hard default) became null, the LoRA page's recommendation
  loraStrengthFollows: v.optional(v.boolean()),
  vae: v.nullable(text(limits?.pathChars)),
  // setups saved before the text encoder choice read as the engine's standard one
  textEncoder: v.optional(v.nullable(text(limits?.pathChars)), ''),
  clipSkip: v.nullable(clipSkipValue),
  steps: v.nullable(imageStepsSchema),
}
/** The sampling fields of a picture setup: ComfyUI sampler and scheduler names, CFG and a negative prompt; null is the recipe's. */
const samplingEntries = {
  sampler: v.nullable(v.pipe(v.string(), v.trim(), v.maxLength(64))),
  scheduler: v.nullable(v.pipe(v.string(), v.trim(), v.maxLength(64))),
  cfg: v.nullable(v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(30))),
  negative: v.nullable(v.pipe(v.string(), v.maxLength(4000))),
}
const editChoiceSchema = v.pipe(
  v.variant('use', [
    v.strictObject({ use: v.literal('generation') }),
    v.strictObject({ use: v.literal('engine'), engine: v.pipe(v.string(), v.regex(/^[a-z][a-z0-9.-]*$/)), ...modelChoiceEntries }),
  ]),
  v.transform((choice) => choice.use === 'engine' ? followLoraStrengths(choice) : choice),
)
/** One level's setup: every field optional (left out: inherited). */
/** The agent fields of a picture setup (lib/picture-setup): how the agent uses the model's and LoRAs' pages and the LoRAs, and workflow parameters. */
const cardUseSchema = v.picklist(['full', 'short', 'off'])
const agentSetupEntries = {
  modelCard: cardUseSchema,
  loraCards: cardUseSchema,
  cardPrompting: v.pipe(v.string(), v.maxLength(4000)),
  loraPolicy: v.picklist(['free', 'keep', 'none']),
  params: v.record(v.pipe(v.string(), v.minLength(1), v.maxLength(120)), v.unknown()),
}
const scopeConfigSchema = v.pipe(v.strictObject({
  engine: v.optional(engineIdSchema),
  modelCard: v.optional(agentSetupEntries.modelCard),
  loraCards: v.optional(agentSetupEntries.loraCards),
  cardPrompting: v.optional(agentSetupEntries.cardPrompting),
  loraPolicy: v.optional(agentSetupEntries.loraPolicy),
  params: v.optional(agentSetupEntries.params),
  model: v.optional(modelChoiceEntries.model),
  loras: v.optional(modelChoiceEntries.loras),
  vae: v.optional(modelChoiceEntries.vae),
  textEncoder: v.optional(v.nullable(text(limits?.pathChars))),
  clipSkip: v.optional(modelChoiceEntries.clipSkip),
  steps: v.optional(modelChoiceEntries.steps),
  sampler: v.optional(samplingEntries.sampler),
  scheduler: v.optional(samplingEntries.scheduler),
  cfg: v.optional(samplingEntries.cfg),
  negative: v.optional(samplingEntries.negative),
  refine: v.optional(refineValue),
  face: v.optional(faceValue),
  edit: v.optional(editChoiceSchema),
  size: v.optional(v.nullable(sessionSizeSchema)),
  loraStrengthFollows: v.optional(v.boolean()),
}), v.transform(followLoraStrengths))
/** A draft with every field set (the /config dialog saves one; the server keeps what differs from what is inherited). */
const resolvedScopeConfigSchema = v.strictObject({
  engine: engineIdSchema,
  ...modelChoiceEntries, sampler: v.optional(samplingEntries.sampler, null), scheduler: v.optional(samplingEntries.scheduler, null), cfg: v.optional(samplingEntries.cfg, null), negative: v.optional(samplingEntries.negative, null), refine: v.optional(refineValue, null), face: v.optional(faceValue, null), edit: editChoiceSchema, size: v.nullable(sessionSizeSchema),
  // drafts saved before the agent fields existed read with the built-in values
  modelCard: v.optional(agentSetupEntries.modelCard, 'full'), loraCards: v.optional(agentSetupEntries.loraCards, 'full'),
  cardPrompting: v.optional(agentSetupEntries.cardPrompting, ''), loraPolicy: v.optional(agentSetupEntries.loraPolicy, 'free'),
  params: v.optional(agentSetupEntries.params, {}),
})
const ruleIdsSchema = list(v.pipe(v.string(), v.minLength(1)), undefined)
// a folder written before folders left engine lines carries `line`: read and dropped
const imageFolderSchema = v.pipe(v.strictObject({
  id: imageIdSchema, name: folderNameSchema, description: text(limits?.descriptionChars), line: v.optional(v.string()),
  parent: v.nullable(imageIdSchema), config: scopeConfigSchema, rules: sessionRulesSchema, hiddenRules: ruleIdsSchema,
  createdAt: timestamp, updatedAt: timestamp,
}), v.transform(({ line: _line, ...folder }) => folder))
// a library written before: its `lines` (line defaults) are read and dropped
const imageLibrarySchema = v.pipe(v.strictObject({
  schemaVersion: v.literal(1), kind: v.literal('image-library'), revision: v.pipe(v.number(), v.integer(), v.minValue(0)),
  lines: v.optional(v.unknown()), folders: list(imageFolderSchema, undefined),
}), v.transform(({ lines: _lines, ...library }) => library))
const scopeKeySchema = v.variant('kind', [
  v.strictObject({ kind: v.literal('folder'), id: imageIdSchema }),
  v.strictObject({ kind: v.literal('session'), id: imageIdSchema }),
])

const learnFeedbackSchema = v.strictObject({
  score: v.pipe(v.number(), v.minValue(0), v.maxValue(10)),
  right: text(limits?.longTextChars), wrong: text(limits?.longTextChars),
})

const judge = policies?.images.judge
const judgeText = text(judge?.textChars)
const imageJudgementSchema = v.strictObject({
  goal: text(judge?.goalChars), score: v.pipe(v.number(), v.minValue(0), v.maxValue(10)), verdict: judgeText,
  strengths: list(judgeText), problems: list(judgeText), fixes: list(judgeText),
  model: text(limits?.modelChars), at: timestamp,
})

const imageSettingsSchema = v.strictObject({
  steps: imageStepsSchema, seed: v.nullable(imageSeedSchema),
})
/** A session's explicit size override (`/config` Size, or "Auto" clears it): snapped/bounded like any other run size. */
const imageSessionSchema = v.strictObject({
  schemaVersion: v.literal(1),
  kind: v.literal('image-session'),
  id: imageIdSchema,
  name: sessionNameSchema,
  description: text(limits?.descriptionChars),
  tags: imageTagsSchema,
  createdAt: timestamp,
  updatedAt: timestamp,
  revision: v.pipe(v.number(), v.integer(), v.minValue(1)),
  pin: v.optional(sessionPinSchema),
  folder: v.optional(v.nullable(imageIdSchema)),
  concept: v.optional(conceptSchema),
  config: v.optional(scopeConfigSchema),
  hiddenRules: v.optional(ruleIdsSchema),
  settings: imageSettingsSchema,
  currentImageId: v.nullable(imageIdSchema),
  lastRunEnded: v.optional(v.nullable(v.strictObject({ status: v.picklist(['error', 'cancelled']), error: v.nullable(v.pipe(v.string(), v.maxLength(2000))), at: v.pipe(v.number(), v.integer(), v.minValue(0)) }))),
  messages: list(agentMessageSchema, policies?.history.messages),
  memory: agentMemorySchema,
  knowledge: v.optional(sessionKnowledgeSchema),
  rules: v.optional(sessionRulesSchema),
  task: v.optional(sessionTaskSchema),
  lastTask: v.optional(sessionTaskSchema),
  overrides: v.optional(sessionOverridesSchema),
  taste: v.optional(sessionTasteSchema),
})

/** The old `learning` field (notes, per-model lessons, pins) is dropped on read; no migration. */
/** Settings keys retired from `ImageSettings` (now a model fact, not a session default): dropped so an old document still reads. */
function withoutRetiredSettings(value: unknown): unknown {
  if (!value || typeof value !== 'object') return value
  const { width: _w, height: _h, ...rest } = value as Record<string, unknown>
  return rest
}

/** A session saved before scopes kept its size in `overrides.size`; it now is the session's own `config.size`. */
function withSizeInConfig(rest: Record<string, unknown>): Record<string, unknown> {
  const overrides = rest.overrides && typeof rest.overrides === 'object' ? rest.overrides as Record<string, unknown> : null
  if (!overrides || !('size' in overrides)) return rest
  const { size, ...others } = overrides
  const config = rest.config && typeof rest.config === 'object' ? rest.config as Record<string, unknown> : {}
  return { ...rest, overrides: others, config: 'size' in config || size === undefined ? config : { ...config, size } }
}

function parseImageSession(value: unknown): ImageSession {
  const { learning: _dropped, settings, ...rest } = (value && typeof value === 'object' ? value : {}) as Record<string, unknown>
  const { pin, ...session } = v.parse(imageSessionSchema, { ...withSizeInConfig(rest), settings: withoutRetiredSettings(settings) })
  // a session pinned to an engine line before sessions could change engine: its engine becomes its own setup's engine
  if (pin && typeof pin === 'object' && !(session.config as Record<string, unknown> | undefined)?.engine) {
    return { ...session, config: { ...(session.config ?? {}), engine: (pin as { engine: string }).engine } } as ImageSession
  }
  return session as ImageSession
}

const parameterValue = v.union([longText, v.pipe(v.number(), v.finite()), v.boolean(), v.array(v.strictObject({ name: v.pipe(v.string(), v.minLength(1)), strength: v.pipe(v.number(), v.finite()) }))])
const status = v.picklist(['running', 'complete', 'error', 'cancelled'])
const operation = v.picklist(['generate', 'edit', 'upload'])

const scratchImageMetadataSchema = v.strictObject({
  schemaVersion: v.literal(1),
  kind: v.literal('scratch-image'),
  id: imageIdSchema,
  session: v.strictObject({ id: imageIdSchema, name: sessionNameSchema }),
  status,
  operation,
  label: imageLabelSchema,
  tags: imageTagsSchema,
  engine: v.optional(engineIdSchema),
  workflow: v.pipe(v.string(), v.regex(/^([a-z0-9][a-z0-9-]*)?$/)),
  prompt: longText,
  parameters: v.record(v.pipe(v.string(), v.regex(/^[a-z_][a-z0-9_]*$/)), parameterValue),
  loraTree: v.optional(list(loraStepSchema, undefined)),
  sourceImageId: v.nullable(imageIdSchema),
  referenceImageId: v.optional(v.nullable(imageIdSchema)),
  replayOf: v.nullable(imageIdSchema),
  variationOf: v.nullable(imageIdSchema),
  origin: v.variant('by', [
    v.strictObject({ by: v.literal('agent'), request: v.nullable(longText), messageId: v.nullable(imageIdSchema), model: v.nullable(text(limits?.modelChars)), brief: v.optional(v.strictObject({ concept: v.string(), rules: v.array(v.string()), goal: v.nullable(v.string()) })) }),
    v.strictObject({ by: v.literal('user'), action: v.picklist(['replay', 'variation']) }),
    v.strictObject({ by: v.literal('upload'), filename: v.pipe(text(limits?.pathChars), v.minLength(1)) }),
  ]),
  image: v.nullable(v.strictObject({
    file: v.literal('image.png'), type: v.literal('image/png'),
    width: v.pipe(v.number(), v.integer(), v.minValue(1)), height: v.pipe(v.number(), v.integer(), v.minValue(1)),
    bytes: v.pipe(v.number(), v.integer(), v.minValue(1)), sha256: v.pipe(v.string(), v.regex(/^[0-9a-f]{64}$/)),
  })),
  error: v.nullable(text(limits?.errorChars)),
  createdAt: timestamp,
  finishedAt: v.nullable(timestamp),
  judgements: v.optional(list(imageJudgementSchema)),
  kept: v.optional(v.strictObject({ at: timestamp })),
  /** Where the picture came from and what the services found in it (src/lib/pictures/types.ts); older images have none. */
  picture: v.optional(storedPictureSchema),
})

function parseScratchImageMetadata(value: unknown): ScratchImageMetadata {
  return v.parse(scratchImageMetadataSchema, value) as ScratchImageMetadata
}

const scratchImageSummarySchema = v.strictObject({
  id: imageIdSchema, sessionId: imageIdSchema, status, operation, label: imageLabelSchema, tags: imageTagsSchema,
  prompt: text(limits?.imageSummaryPromptChars), sourceImageId: v.nullable(imageIdSchema),
  width: v.nullable(v.number()), height: v.nullable(v.number()), createdAt: timestamp, finishedAt: v.nullable(timestamp),
  score: v.optional(v.pipe(v.number(), v.minValue(0), v.maxValue(10))),
  kept: v.optional(v.boolean()),
  engine: v.optional(engineIdSchema),
  model: v.optional(text(limits?.pathChars)),
})

const scratchImageIndexSchema = v.strictObject({
  schemaVersion: v.literal(1),
  images: v.array(scratchImageSummarySchema),
})

function parseScratchImageIndex(value: unknown): { schemaVersion: 1; images: ScratchImageSummary[] } {
  return v.parse(scratchImageIndexSchema, value) as { schemaVersion: 1; images: ScratchImageSummary[] }
}

const imageSessionUpdateSchema = v.strictObject({
  sessionId: imageIdSchema,
  expectedRevision: v.pipe(v.number(), v.integer(), v.minValue(1)),
  name: v.optional(sessionNameSchema),
  description: v.optional(text(limits?.descriptionChars)),
  concept: v.optional(conceptSchema),
  tags: v.optional(imageTagsSchema),
  settings: v.optional(imageSettingsSchema),
})

function parseImageSessionUpdate(value: unknown): ImageSessionUpdate {
  const { settings, ...rest } = (value && typeof value === 'object' ? value : {}) as Record<string, unknown>
  return v.parse(imageSessionUpdateSchema, { ...rest, ...(settings !== undefined ? { settings: withoutRetiredSettings(settings) } : {}) }) as ImageSessionUpdate
}

function parseImageJudgement(value: unknown): ImageJudgement {
  return v.parse(imageJudgementSchema, value) as ImageJudgement
}

function parseSessionKnowledge(value: unknown): SessionKnowledge {
  return v.parse(sessionKnowledgeSchema, value) as SessionKnowledge
}

function parseSessionRules(value: unknown): SessionRule[] {
  return v.parse(sessionRulesSchema, value) as SessionRule[]
}

function parseSessionTaste(value: unknown): SessionTaste {
  return v.parse(sessionTasteSchema, value) as SessionTaste
}
function parseSessionTask(value: unknown): SessionTask | null {
  return v.parse(sessionTaskSchema, value) as SessionTask | null
}

function parseSessionOverrides(value: unknown): SessionOverrides {
  return v.parse(sessionOverridesSchema, value) as SessionOverrides
}

function parseLearnFeedback(value: unknown): LearnFeedback {
  return v.parse(learnFeedbackSchema, value) as LearnFeedback
}

function parseKnowledgeEntry(value: unknown): KnowledgeEntry {
  return v.parse(knowledgeEntrySchema, value) as KnowledgeEntry
}

function parseImageLibrary(value: unknown): ImageLibrary {
  return v.parse(imageLibrarySchema, value) as ImageLibrary
}

function parseImageFolder(value: unknown): ImageFolder {
  return v.parse(imageFolderSchema, value) as ImageFolder
}

function parseScopeConfig(value: unknown): ScopeConfig {
  return v.parse(scopeConfigSchema, value) as ScopeConfig
}

return {
  parseImageJudgement, imageJudgementSchema, sessionNameSchema, imageTagsSchema, imageLabelSchema, imageDimensionSchema, imageStepsSchema,
  imageSettingsSchema, imageSessionSchema, parseImageSession, scratchImageMetadataSchema, parseScratchImageMetadata, scratchImageSummarySchema,
  scratchImageIndexSchema, parseScratchImageIndex, imageSessionUpdateSchema, parseImageSessionUpdate,
  sessionKnowledgeSchema, parseSessionKnowledge, knowledgeEntrySchema, parseKnowledgeEntry, sessionRulesSchema, parseSessionRules,
  sessionTaskSchema, parseSessionTask, sessionTasteSchema, parseSessionTaste, sessionOverridesSchema, parseSessionOverrides, learnFeedbackSchema, parseLearnFeedback, loraStepSchema,
  engineIdSchema, conceptSchema, folderNameSchema, scopeConfigSchema, parseScopeConfig, resolvedScopeConfigSchema,
  ruleIdsSchema, imageFolderSchema, parseImageFolder, imageLibrarySchema, parseImageLibrary, scopeKeySchema, sessionSizeSchema,
}
}

export const parseImageSession = (value: unknown, policies: AppPolicies | null): ImageSession => createImageValidation(policies).parseImageSession(value)
export const parseImageSessionUpdate = (value: unknown, policies: AppPolicies | null): ImageSessionUpdate => createImageValidation(policies).parseImageSessionUpdate(value)
export const parseScratchImageMetadata = (value: unknown, policies: AppPolicies | null): ScratchImageMetadata => createImageValidation(policies).parseScratchImageMetadata(value)
export const parseScratchImageIndex = (value: unknown, policies: AppPolicies | null): { schemaVersion: 1; images: ScratchImageSummary[] } => createImageValidation(policies).parseScratchImageIndex(value)
export const parseSessionKnowledge = (value: unknown, policies: AppPolicies | null): SessionKnowledge => createImageValidation(policies).parseSessionKnowledge(value)
export const parseSessionRules = (value: unknown, policies: AppPolicies | null): SessionRule[] => createImageValidation(policies).parseSessionRules(value)
export const parseSessionTask = (value: unknown, policies: AppPolicies | null): SessionTask | null => createImageValidation(policies).parseSessionTask(value)
export const parseSessionOverrides = (value: unknown, policies: AppPolicies | null): SessionOverrides => createImageValidation(policies).parseSessionOverrides(value)
export const parseLearnFeedback = (value: unknown, policies: AppPolicies | null): LearnFeedback => createImageValidation(policies).parseLearnFeedback(value)
export const parseImageLibrary = (value: unknown, policies: AppPolicies | null): ImageLibrary => createImageValidation(policies).parseImageLibrary(value)

/** Matches a summary against a free-text filter: words in the label, tags, prompt, or an id prefix. */
export function matchesImageQuery(image: ScratchImageSummary & { sessionName?: string }, query: string): boolean {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return true
  const haystack = `${image.label} ${image.tags.join(' ')} ${image.prompt} ${image.sessionName ?? ''}`.toLowerCase()
  return words.every((word) => haystack.includes(word) || image.id.startsWith(word) || image.sessionId.startsWith(word))
}

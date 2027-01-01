import * as v from 'valibot'
import { followLoraStrengths, type LoraStep } from '~/lib/image-inference/loras'
import { agentIdSchema } from '~/lib/agents/validation'
import { createAgentUseSchema } from '~/lib/image-inference/config'
import type { AppPolicies } from '~/lib/policies/schema'
import { imageControlEntries } from '~/lib/image-inference/control-schema'
import { storedPictureSchema } from '~/lib/pictures/stored-schema'
import { list, text, positiveInteger } from '~/lib/validation/bounds'
import { CAMERA_ELEVATIONS, type QwenMove, type RestageGuide } from '~/lib/image-inference/moves'
import type { EditBoard, EditIndex, EditOrigin, EditRequest, EditStack, EditVersion } from './types'
import type { DetailOrigin, DetailReference, DetailRequest, DetailSession, DetailVersion } from './detail'

export const editIdSchema = agentIdSchema
const timestamp = v.pipe(v.number(), v.finite(), v.minValue(0))
const seedSchema = v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER))))
const count = v.pipe(v.number(), v.integer(), v.minValue(0))

/** A version's or reference's `picture` block (src/lib/pictures/types.ts), checked by the shared schema. */
const pictureBlock = v.optional(storedPictureSchema)

/**
 * Schemas for Image Edit's stored documents. With policies, text bounds apply (new and changed values); with null only
 * the stored format is checked, so lowering a policy never hides what is already saved.
 */
export function createEditValidation(policies: AppPolicies | null) {
  const limits = policies?.validation
  const nameSchema = v.pipe(text(limits?.nameChars), v.trim(), v.minLength(1))
  const descriptionSchema = text(limits?.descriptionChars)
  const labelSchema = v.pipe(text(limits?.labelChars), v.trim(), v.minLength(1))
  const longText = text(limits?.longTextChars)
  const errorSchema = v.nullable(text(limits?.errorChars))
  const pathName = v.pipe(text(limits?.pathChars), v.minLength(1))
  const sizeText = v.pipe(text(limits?.identifierChars), v.trim(), v.minLength(1))

  // Same shape as LoraStep (src/lib/image-inference/loras.ts): a base LoRA, or a merged group whose member shares sum to 1.
  const loraStepSchema: v.GenericSchema<LoraStep> = v.variant('kind', [
    v.strictObject({ kind: v.literal('base'), name: pathName, strength: v.nullable(v.pipe(v.number(), v.finite())) }),
    v.strictObject({
      kind: v.literal('group'), strength: v.nullable(v.pipe(v.number(), v.finite())),
      members: v.pipe(v.array(v.strictObject({ name: pathName, share: v.pipe(v.number(), v.minValue(0), v.maxValue(1)) })), v.minLength(1)),
    }),
  ])
  // a stored strength 1 (the old hard default) becomes null once, the LoRA page's recommendation; `loraStrengthFollows` marks it done
  const setupSchema = v.pipe(
    v.strictObject({ model: text(limits?.pathChars), loras: list(loraStepSchema), loraStrengthFollows: v.optional(v.boolean()), agent: v.optional(createAgentUseSchema(limits?.longTextChars)) }),
    v.transform(followLoraStrengths),
  )

  const originSchema: v.GenericSchema<EditOrigin> = v.variant('by', [
    v.strictObject({ by: v.literal('file'), filename: v.pipe(text(limits?.nameChars), v.trim(), v.minLength(1)) }),
    v.strictObject({ by: v.literal('library'), sessionId: editIdSchema, imageId: editIdSchema, label: text(limits?.labelChars) }),
    v.strictObject({ by: v.literal('picture'), source: v.pipe(text(limits?.identifierChars), v.minLength(1)), ref: v.pipe(text(limits?.pathChars), v.minLength(1)), label: text(limits?.labelChars) }),
    v.strictObject({ by: v.literal('split'), stackId: editIdSchema, versionId: editIdSchema }),
  ])

  const strengthSchema = v.pipe(v.number(), v.minValue(0), v.maxValue(1))
  const resizeFit = v.picklist(['contain', 'crop', 'stretch'])
  const requestSchema: v.GenericSchema<EditRequest> = v.variant('operation', [
    v.strictObject({
      operation: v.literal('edit'), instruction: v.pipe(text(limits?.instructionChars), v.trim(), v.minLength(1)), size: v.optional(sizeText),
      fit: v.optional(v.picklist(['extend', 'crop', 'reframe'])),
      reference: v.optional(v.nullable(v.strictObject({ stackId: editIdSchema, versionId: editIdSchema }))), seed: seedSchema,
      control: v.optional(v.strictObject({ ...imageControlEntries, picture: v.optional(v.nullable(v.strictObject({ stackId: editIdSchema, versionId: editIdSchema }))) })),
    }),
    v.strictObject({ operation: v.literal('fill'), instruction: v.pipe(text(limits?.instructionChars), v.trim(), v.minLength(1)), size: sizeText, seed: seedSchema }),
    v.strictObject({ operation: v.literal('resize'), size: sizeText, fit: resizeFit }),
    v.strictObject({ operation: v.literal('enhance'), size: sizeText, fit: resizeFit, strength: strengthSchema, prompt: v.optional(longText), upscaler: v.optional(v.picklist(['photo', 'art', 'kandinsky'])), seed: seedSchema }),
  ])

  const parametersSchema = v.record(v.string(), v.union([
    v.string(), v.number(), v.boolean(), v.array(v.strictObject({ name: v.string(), strength: v.number() })),
  ]))
  const imageSchema = v.strictObject({ width: positiveInteger, height: positiveInteger, bytes: positiveInteger })

  // versions stored before improved versions existed have no `improved`: they read as ordinary ones
  const versionSchema: v.GenericSchema<unknown, EditVersion> = v.strictObject({
    id: editIdSchema,
    parentId: v.nullable(editIdSchema),
    operation: v.picklist(['original', 'edit', 'fill', 'resize', 'enhance']),
    status: v.picklist(['queued', 'running', 'complete', 'failed', 'cancelled']),
    label: labelSchema,
    request: v.nullable(requestSchema),
    then: v.picklist(['none', 'pick', 'original', 'replace']),
    improved: v.optional(v.boolean(), false),
    batch: v.nullable(v.string()),
    by: v.picklist(['user', 'agent']),
    workflow: v.nullable(v.string()),
    parameters: parametersSchema,
    image: v.nullable(imageSchema),
    error: errorSchema,
    createdAt: timestamp,
    startedAt: v.nullable(timestamp),
    finishedAt: v.nullable(timestamp),
    picture: pictureBlock,
  })

  const stackSchema: v.GenericSchema<unknown, EditStack> = v.pipe(v.strictObject({
    schemaVersion: v.literal(1),
    kind: v.literal('edit-stack'),
    id: editIdSchema,
    name: nameSchema,
    origin: originSchema,
    original: editIdSchema,
    pick: editIdSchema,
    versions: v.pipe(v.array(versionSchema), v.minLength(1)),
    createdAt: timestamp,
    updatedAt: timestamp,
  }), v.check((stack) => {
    const ids = new Set(stack.versions.map((version) => version.id))
    return ids.size === stack.versions.length && ids.has(stack.original) && ids.has(stack.pick)
  }, 'A stack needs unique versions, with its original and pick among them.'))

  const boardSchema: v.GenericSchema<EditBoard> = v.strictObject({
    schemaVersion: v.literal(1),
    kind: v.literal('edit-board'),
    id: editIdSchema,
    name: nameSchema,
    description: descriptionSchema,
    setup: setupSchema,
    createdAt: timestamp,
    updatedAt: timestamp,
  })

  const summarySchema = v.strictObject({
    id: editIdSchema,
    name: nameSchema,
    origin: v.picklist(['file', 'library', 'picture', 'split']),
    face: v.nullable(v.strictObject({ versionId: editIdSchema, width: positiveInteger, height: positiveInteger })),
    original: editIdSchema,
    versions: count,
    improved: v.optional(count, 0),
    queued: count,
    failed: count,
    createdAt: timestamp,
    updatedAt: timestamp,
  })
  const indexSchema: v.GenericSchema<unknown, EditIndex> = v.strictObject({
    schemaVersion: v.literal(1), kind: v.literal('edit-index'), boardId: editIdSchema, stacks: v.array(summarySchema),
  })

  return {
    nameSchema, setupSchema, originSchema, requestSchema, versionSchema, stackSchema, boardSchema, indexSchema,
    parseEditBoard: (value: unknown) => v.parse(boardSchema, value),
    parseEditStack: (value: unknown) => v.parse(stackSchema, value),
    parseEditIndex: (value: unknown) => v.parse(indexSchema, value),
    parseEditRequest: (value: unknown) => v.parse(requestSchema, value),
    parseEditOrigin: (value: unknown) => v.parse(originSchema, value),
  }
}

/** The guides a restage can follow (`RestageGuide`). */
const RESTAGE_GUIDES = ['depth', 'canny', 'lineart', 'scribble', 'pose'] as const satisfies readonly RestageGuide[]

/**
 * Schemas for Image › Edit › Detail's stored documents and requests, bounded like the Bulk ones (policies for new and
 * changed values, null for the stored format only).
 */
export function createDetailValidation(policies: AppPolicies | null) {
  const edit = createEditValidation(policies)
  const limits = policies?.validation
  const nameSchema = edit.nameSchema
  const descriptionSchema = text(limits?.descriptionChars)
  const labelSchema = v.pipe(text(limits?.labelChars), v.trim(), v.minLength(1))
  const noteSchema = text(limits?.descriptionChars)
  const errorSchema = v.nullable(text(limits?.errorChars))
  const instructionSchema = v.pipe(text(limits?.instructionChars), v.trim(), v.minLength(1))
  const sizeText = v.pipe(text(limits?.identifierChars), v.trim(), v.minLength(1))
  /** A reference's name: what `{{name}}` says. Word-safe: letters, digits, - and _ (at most 32). */
  const referenceNameSchema = v.pipe(v.string(), v.trim(), v.minLength(1, 'Give the reference a name.'), v.maxLength(32, 'A reference name has at most 32 characters.'),
    v.regex(/^[\p{L}\p{N}_-]+$/u, 'Use letters, digits, - and _ only in a reference name (no spaces).'))
  const handle = v.pipe(text(limits?.nameChars), v.trim(), v.minLength(1))
  const strength = v.optional(v.pipe(v.number(), v.minValue(0), v.maxValue(2)))

  const originSchema: v.GenericSchema<unknown, DetailOrigin> = v.variant('by', [
    v.strictObject({ by: v.literal('file'), filename: v.pipe(text(limits?.nameChars), v.trim(), v.minLength(1)) }),
    v.strictObject({ by: v.literal('library'), sessionId: editIdSchema, imageId: editIdSchema, label: text(limits?.labelChars) }),
    v.strictObject({ by: v.literal('picture'), source: v.pipe(text(limits?.identifierChars), v.minLength(1)), ref: v.pipe(text(limits?.pathChars), v.minLength(1)), label: text(limits?.labelChars) }),
    v.strictObject({ by: v.literal('bulk'), boardId: editIdSchema, stackId: editIdSchema, versionId: editIdSchema }),
    v.strictObject({ by: v.literal('plugin'), plugin: v.pipe(text(limits?.identifierChars), v.minLength(1)), label: text(limits?.labelChars) }),
    v.strictObject({ by: v.literal('version'), versionId: editIdSchema }),
  ])

  const moveSchema: v.GenericSchema<unknown, QwenMove> = v.variant('move', [
    v.strictObject({
      move: v.literal('camera'), view: v.union([handle, v.pipe(v.number(), v.finite())]), elevation: v.optional(v.picklist(CAMERA_ELEVATIONS)),
      closeUp: v.optional(v.boolean()), strength,
    }),
    v.strictObject({ move: v.literal('pose'), from: handle, strength }),
    v.strictObject({ move: v.literal('restage'), from: handle, guide: v.picklist(RESTAGE_GUIDES), prompt: instructionSchema, strength }),
    v.strictObject({ move: v.literal('outfit'), from: handle, what: instructionSchema }),
    v.strictObject({ move: v.literal('relight'), light: instructionSchema }),
    v.strictObject({ move: v.literal('extend'), aspect: v.optional(sizeText), size: v.optional(sizeText), fill: v.optional(text(limits?.instructionChars)) }),
    v.strictObject({ move: v.literal('next-scene'), words: instructionSchema }),
  ])

  const resizeFit = v.picklist(['contain', 'crop', 'stretch'])
  const requestSchema: v.GenericSchema<unknown, DetailRequest> = v.variant('operation', [
    v.strictObject({ operation: v.literal('edit'), instruction: instructionSchema, keepIdentity: v.optional(v.boolean()), size: v.optional(sizeText), seed: seedSchema }),
    v.strictObject({ operation: v.literal('move'), move: moveSchema, seed: seedSchema }),
    v.strictObject({
      operation: v.literal('enhance'), size: sizeText, strength: v.pipe(v.number(), v.minValue(0), v.maxValue(1)),
      prompt: v.optional(text(limits?.longTextChars)), upscaler: v.optional(v.picklist(['photo', 'art', 'kandinsky'])), seed: seedSchema,
    }),
    v.strictObject({ operation: v.literal('resize'), size: sizeText, fit: resizeFit }),
    v.strictObject({
      operation: v.literal('decompose'), layers: v.pipe(v.number(), v.integer(), v.minValue(2), v.maxValue(8)),
      prompt: v.optional(text(limits?.longTextChars)), seed: seedSchema,
    }),
  ])

  const parametersSchema = v.record(v.string(), v.union([
    v.string(), v.number(), v.boolean(), v.array(v.strictObject({ name: v.string(), strength: v.number() })),
  ]))
  const imageSchema = v.strictObject({ width: positiveInteger, height: positiveInteger, bytes: positiveInteger })
  const usedSchema = v.array(v.strictObject({ id: editIdSchema, name: v.string() }))

  const versionSchema: v.GenericSchema<unknown, DetailVersion> = v.strictObject({
    id: editIdSchema,
    parentId: v.nullable(editIdSchema),
    operation: v.picklist(['original', 'edit', 'move', 'enhance', 'resize', 'decompose']),
    status: v.picklist(['queued', 'running', 'complete', 'failed', 'cancelled']),
    label: labelSchema,
    request: v.nullable(requestSchema),
    used: usedSchema,
    batch: v.nullable(v.string()),
    by: v.picklist(['user', 'agent']),
    origin: v.nullable(originSchema),
    workflow: v.nullable(v.string()),
    parameters: parametersSchema,
    image: v.nullable(imageSchema),
    error: errorSchema,
    createdAt: timestamp,
    startedAt: v.nullable(timestamp),
    finishedAt: v.nullable(timestamp),
    picture: pictureBlock,
  })

  // a stored name only has to be a string (a rename rule changed later never hides a saved reference)
  const referenceSchema: v.GenericSchema<unknown, DetailReference> = v.strictObject({
    id: editIdSchema, name: policies ? referenceNameSchema : v.pipe(v.string(), v.minLength(1)), note: noteSchema, origin: originSchema, image: imageSchema, addedAt: timestamp, picture: pictureBlock,
  })

  const sessionSchema: v.GenericSchema<unknown, DetailSession> = v.pipe(v.strictObject({
    schemaVersion: v.literal(1),
    kind: v.literal('edit-detail'),
    id: editIdSchema,
    name: nameSchema,
    description: descriptionSchema,
    main: v.nullable(editIdSchema),
    original: v.nullable(editIdSchema),
    versions: v.array(versionSchema),
    references: v.array(referenceSchema),
    setup: edit.setupSchema,
    createdAt: timestamp,
    updatedAt: timestamp,
  }), v.check((session) => {
    const ids = new Set(session.versions.map((version) => version.id))
    const names = new Set(session.references.map((reference) => reference.name.toLowerCase()))
    return ids.size === session.versions.length && names.size === session.references.length
      && (session.main === null || ids.has(session.main)) && (session.original === null || ids.has(session.original))
  }, 'A session needs unique versions and reference names, with its main and original pictures among its versions.'))

  return {
    nameSchema, referenceNameSchema, originSchema, moveSchema, requestSchema, versionSchema, referenceSchema, sessionSchema,
    parseDetailSession: (value: unknown) => v.parse(sessionSchema, value),
    parseDetailRequest: (value: unknown) => v.parse(requestSchema, value),
    parseDetailOrigin: (value: unknown) => v.parse(originSchema, value),
  }
}

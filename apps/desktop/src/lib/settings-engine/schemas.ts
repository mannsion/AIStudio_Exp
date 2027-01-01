import * as v from 'valibot'
import { savesImageSetup } from '../agents/catalog'
import { engineRegistry } from '../engines'
import type { JsonValue } from '../json'
import { createFaceChoiceSchema } from '../image-inference/face'
import { createImageInferenceSchema } from '../image-inference/config'
import { followLoraStrengths } from '../image-inference/loras'
import { createImageLearningSchema, IMAGE_LEARNING_DOCUMENT } from '../image-inference/learning'
import { createRefineChoiceSchema } from '../image-inference/refine'
import { createAppSettingsSchema, customProviderIds } from '../app-settings'
import { catalogSchema, type AppCatalog } from '../catalog/schema'
import { pluginSettingsSchema } from '../plugins/config'
import { policiesSchema, type AppPolicies } from '../policies/schema'
import { serviceSettingsSchema } from '../services/config'
import { startupSettingsSchema } from '../startup/config'
import { createTabSettingsOverrideSchema } from '../tabs/settings'
import { createUiPreferencesSchema } from '../ui-state'
import { createPluginCreationSchema } from '~/plugins/registry/settings'

const number = (min: number, max: number) => v.pipe(v.number(), v.finite(), v.minValue(min), v.maxValue(max))
/** A plain JSON value (workflow parameters): finite numbers, strings, booleans, null, lists and plain objects. */
const isJsonValue = (value: unknown): value is JsonValue => value === null || typeof value === 'string' || typeof value === 'boolean'
  || (typeof value === 'number' && Number.isFinite(value))
  || (Array.isArray(value) && value.every(isJsonValue))
  || (typeof value === 'object' && value !== null && Object.values(value).every(isJsonValue))

/**
 * A picture setup (lib/picture-setup/types.ts): every field optional, each checked for its shape and bounds with the same
 * limits the image inference config uses. Stored in workspace/settings `pictures` and sent by the picture editors' saves.
 */
export function createPictureSetupSchema(catalog: AppCatalog, policies: AppPolicies) {
  const engineId = v.picklist(engineRegistry(catalog).image.map((engine) => engine.id))
  const modelName = v.pipe(v.string(), v.maxLength(policies.validation.pathChars))
  const strength = v.nullable(number(policies.validation.loraStrength.min, policies.validation.loraStrength.max))
  const integer = (min: number, max: number) => v.pipe(number(min, max), v.integer())
  const loraStep = v.variant('kind', [
    v.strictObject({ kind: v.literal('base'), name: modelName, strength }),
    v.strictObject({ kind: v.literal('group'), strength, members: v.array(v.strictObject({ name: modelName, share: v.pipe(v.number(), v.finite(), v.minValue(0.0001)) })) }),
  ])
  const choice = {
    model: v.optional(modelName),
    loras: v.optional(v.array(loraStep)),
    loraStrengthFollows: v.optional(v.boolean()),
    vae: v.optional(v.nullable(modelName)),
    textEncoder: v.optional(v.nullable(modelName)),
    clipSkip: v.optional(v.nullable(integer(policies.validation.clipSkip.min, policies.validation.clipSkip.max))),
    steps: v.optional(v.nullable(integer(policies.images.steps.min, policies.images.steps.max))),
  }
  const side = integer(policies.images.dimensions.min, policies.images.dimensions.max)
  const cardUse = v.picklist(['full', 'short', 'off'])
  return v.pipe(v.strictObject({
    engine: v.optional(engineId),
    preset: v.optional(v.nullable(v.pipe(v.string(), v.maxLength(policies.validation.identifierChars)))),
    ...choice,
    refine: v.optional(v.nullable(createRefineChoiceSchema(policies))),
    face: v.optional(v.nullable(createFaceChoiceSchema(policies))),
    size: v.optional(v.nullable(v.strictObject({ width: side, height: side }))),
    edit: v.optional(v.variant('use', [
      v.strictObject({ use: v.literal('generation') }),
      v.strictObject({ use: v.literal('engine'), engine: engineId, ...choice }),
    ])),
    modelCard: v.optional(cardUse),
    loraCards: v.optional(cardUse),
    cardPrompting: v.optional(v.pipe(v.string(), v.maxLength(policies.validation.settingsTextChars))),
    loraPolicy: v.optional(v.picklist(['free', 'keep', 'none'])),
    params: v.optional(v.record(v.string(), v.custom<JsonValue>(isJsonValue, 'Workflow parameters are JSON values.'))),
  }), v.transform(followLoraStrengths))
}

/** The `workspace/settings` document's schema. */
export function createWorkspaceSettingsSchema(catalog: AppCatalog, policies: AppPolicies) {
const fontFamily = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(policies.ui.fontFamilyChars))
const fontSize = number(policies.ui.typography.min, policies.ui.typography.max)
const typography = v.strictObject({
  sans: fontFamily, serif: fontFamily, mono: fontFamily,
  baseSize: fontSize, headingSize: fontSize, uiSize: fontSize, monoSize: fontSize, smallSize: fontSize,
})
const picture = createPictureSetupSchema(catalog, policies)
return v.strictObject({
  nsfw: v.boolean(),
  tree: v.strictObject({ indent: number(policies.ui.tree.indent.min, policies.ui.tree.indent.max), gap: number(policies.ui.tree.gap.min, policies.ui.tree.gap.max), control: number(policies.ui.tree.control.min, policies.ui.tree.control.max) }),
  typography,
  tabs: v.optional(createTabSettingsOverrideSchema(policies)),
  agents: v.strictObject(Object.fromEntries(catalog.agentProfiles.filter((profile) => savesImageSetup(profile.id, catalog)).map((profile) => [profile.id, v.strictObject({ imageInference: createImageInferenceSchema(catalog, policies) })]))),
  /** Picture defaults: every engine (`all`), then each image engine's own (`engines`, by engine id). */
  pictures: v.strictObject({ all: picture, engines: v.record(v.string(), picture) }),
})
}


/**
 * The value schema of a JSON settings document, for the structured editor's controls (choices, bounds, kinds); null
 * for a document checked by hand (app/conductor). Validation uses the same schemas (server/settings-engine/validate.ts).
 */
export function settingsSchemaFor(id: string, catalog: AppCatalog, policies: AppPolicies, value?: unknown): v.GenericSchema | null {
  switch (id) {
    case 'app/settings': return createAppSettingsSchema(catalog, policies, customProviderIds(value))
    case 'app/catalog': return catalogSchema
    case 'app/policies': return policiesSchema
    case 'app/startup': return startupSettingsSchema
    case 'app/services': return serviceSettingsSchema
    case 'app/plugins': return pluginSettingsSchema
    case 'app/ui': return createUiPreferencesSchema(policies)
    case 'workspace/settings': return createWorkspaceSettingsSchema(catalog, policies)
    case 'workspace/creation': return createPluginCreationSchema(catalog, policies)
    case IMAGE_LEARNING_DOCUMENT: return createImageLearningSchema(policies)
    default: return null
  }
}

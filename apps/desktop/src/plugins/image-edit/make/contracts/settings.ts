import * as v from 'valibot'
import type { AppPolicies } from '~/lib/policies/schema'
import { createImageValidation, imageSeedSchema } from './validation'

export function imageCreationSchemaEntries(policies: AppPolicies) {
  const { imageDimensionSchema, imageStepsSchema } = createImageValidation(policies)
  // `ImageSettings` dropped width/height (sizes now come from Weightroom per model); a workspace override saved
  // before that still has them (no migration hook exists for workspace-scoped documents, only global ones), so
  // this creation-only schema still accepts and then drops them, rather than failing to read an old override.
  const settingsSchema = v.pipe(
    v.strictObject({ width: v.optional(imageDimensionSchema), height: v.optional(imageDimensionSchema), steps: imageStepsSchema, seed: v.nullable(imageSeedSchema) }),
    v.transform(({ width: _w, height: _h, ...rest }) => rest),
  )
  return { imageSession: v.strictObject({ settings: settingsSchema }) }
}
export type ImageSessionCreationSettings = v.InferOutput<ReturnType<typeof imageCreationSchemaEntries>['imageSession']>

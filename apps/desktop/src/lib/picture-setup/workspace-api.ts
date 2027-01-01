import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { resources } from '~/lib/events/resources'
import type { PictureSetup, SetupLevel } from './types'

/** Server functions for the open workspace's picture defaults (src/server/picture-setup/workspace.ts). */

/** The levels of the workspace for an engine (all engines only when null), top first. */
export const getWorkspacePictureLevels = createServerFn({ method: 'POST' })
  .validator((value: { engine: string | null }) => v.parse(v.strictObject({ engine: v.nullable(v.string()) }), value))
  .handler(async ({ data }): Promise<SetupLevel[]> => {
    const { workspacePictureLevels } = await import('~/server/picture-setup/workspace')
    return workspacePictureLevels(data.engine)
  })

/** One workspace level to save: `all` or an image engine's id; null clears it. */
export type SavePictureInput = { scope: 'all' | string; set: PictureSetup | null }

export const saveWorkspacePictureSetup = createServerFn({ method: 'POST' })
  .validator(async (value: SavePictureInput): Promise<SavePictureInput> => {
    const { readRuntimeConfiguration } = await import('~/server/policies/configuration')
    const { createPictureSetupSchema } = await import('~/lib/settings-engine/schemas')
    const { catalog, policies } = await readRuntimeConfiguration()
    return v.parse(v.strictObject({ scope: v.string(), set: v.nullable(createPictureSetupSchema(catalog, policies)) }), value) as SavePictureInput
  })
  .handler(async ({ data }) => {
    const { saveWorkspacePicture } = await import('~/server/picture-setup/workspace')
    await saveWorkspacePicture(data.scope, data.set)
    return { ok: true as const }
  })

/** The workspace's levels for an engine; a settings change in the workspace refreshes it. */
export const workspacePictureQuery = (engine: string | null) => queryOptions({
  queryKey: ['picture-setup', 'workspace', engine],
  queryFn: () => getWorkspacePictureLevels({ data: { engine } }),
  meta: { reads: [...resources.effectiveSettings('workspace/settings')] },
})

import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { createTabSettingsOverrideSchema } from '../tabs/settings'
import type { AppPolicies } from '../policies/schema'

/**
 * The open workspace's effective settings, stored by the versioned settings engine.
 * A patch sets the given keys; `null` restores a key to the global workspace default.
 */
const bounded = (min: number, max: number) => v.pipe(v.number(), v.integer(), v.minValue(min), v.maxValue(max))

export const createWorkspaceSettingsPatchSchema = (policies: AppPolicies) => v.strictObject({
  /** NSFW content and its controls (weightroom's "Show NSFW" included); off unless allowed here */
  nsfw: v.optional(v.nullable(v.boolean())),
  tree: v.optional(v.nullable(v.strictObject({ indent: v.optional(bounded(policies.ui.tree.indent.min, policies.ui.tree.indent.max)), gap: v.optional(bounded(policies.ui.tree.gap.min, policies.ui.tree.gap.max)), control: v.optional(bounded(policies.ui.tree.control.min, policies.ui.tree.control.max)) }))),
  tabs: v.optional(v.nullable(createTabSettingsOverrideSchema(policies))),
})

export type WorkspaceSettingsPatch = v.InferOutput<ReturnType<typeof createWorkspaceSettingsPatchSchema>>

export const saveWorkspaceSettings = createServerFn({ method: 'POST' })
  .validator(async (data: { storeId: string; patch: WorkspaceSettingsPatch }) => {
    const { readPolicies } = await import('~/server/policies/store')
    return v.parse(v.strictObject({ storeId: v.pipe(v.string(), v.uuid()), patch: createWorkspaceSettingsPatchSchema(await readPolicies()) }), data)
  })
  .handler(async ({ data }) => {
    const { workspaceSettingsStore } = await import('~/server/workspaces/settings')
    const { activeWorkspace } = await import('~/server/workspaces/session')
    if (activeWorkspace()?.storeId !== data.storeId) throw new Error('The workspace changed. Reload its settings before saving.')
    await workspaceSettingsStore.patch(data.patch)
    return { ok: true as const }
  })

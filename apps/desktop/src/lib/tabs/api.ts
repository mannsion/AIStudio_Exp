import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { type CenterTab, createCenterTabsSchema } from './types'

/** Server functions for the center's tabs (src/server/tabs/): the open workspace's tab list. */
export const getWorkspaceTabs = createServerFn({ method: 'GET' }).validator((data: { storeId: string }) => v.parse(v.strictObject({ storeId: v.pipe(v.string(), v.uuid()) }), data)).handler(async ({ data }): Promise<CenterTab[]> => {
  const { workspaceTabsStore } = await import('~/server/tabs/store')
  const { activeWorkspace } = await import('~/server/workspaces/session')
  if (activeWorkspace()?.storeId !== data.storeId) throw new Error('The workspace changed. Reload its tabs.')
  return workspaceTabsStore.read()
})

export const saveWorkspaceTabs = createServerFn({ method: 'POST' })
  .validator(async (data: { storeId: string; tabs: CenterTab[] }) => {
    const { readPolicies } = await import('~/server/policies/store')
    return v.parse(v.strictObject({ storeId: v.pipe(v.string(), v.uuid()), tabs: createCenterTabsSchema(await readPolicies()) }), data)
  })
  .handler(async ({ data }) => {
    const { workspaceTabsStore } = await import('~/server/tabs/store')
    const { activeWorkspace } = await import('~/server/workspaces/session')
    if (activeWorkspace()?.storeId !== data.storeId) throw new Error('The workspace changed. Reload its tabs.')
    await workspaceTabsStore.write(data.tabs)
    return { ok: true as const }
  })

/** The tab list of the workspace named `workspace` (the key changes with the workspace, so a switch loads its own). */
export const workspaceTabsQuery = (workspace: string) => queryOptions({
  queryKey: ['workspace', 'tabs', workspace],
  queryFn: () => getWorkspaceTabs({ data: { storeId: workspace } }),
  staleTime: Infinity,
})

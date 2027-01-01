import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { ImagePrompting } from '../image-inference/prompting'
import type { AgentDocSummary } from './types'

/**
 * Agent-document summaries and resolved image prompting. Editing uses the guarded,
 * versioned settings-engine API rather than a second document mutation endpoint.
 */
export const listAgentDocs = createServerFn({ method: 'GET' }).handler(async (): Promise<AgentDocSummary[]> => {
  const { agentDocStore } = await import('~/server/agent-docs/store')
  return agentDocStore.list()
})

/** How each image engine is prompted in the open workspace (for /config and the hero studio). */
export const getImagePrompting = createServerFn({ method: 'POST' })
  .validator((value: { storeId: string }) => v.parse(v.strictObject({ storeId: v.pipe(v.string(), v.uuid()) }), value))
  .handler(async ({ data }): Promise<ImagePrompting> => {
    const [{ agentDocStore }, { activeWorkspace }] = await Promise.all([import('~/server/agent-docs/store'), import('~/server/workspaces/session')])
    const workspace = activeWorkspace()
    if (!workspace || workspace.storeId !== data.storeId) throw new Error('The workspace changed. Reload image settings.')
    const prompting = (await agentDocStore.load()).prompting
    if (activeWorkspace() !== workspace) throw new Error('The workspace changed. Reload image settings.')
    return prompting
  })

export const agentDocsQuery = queryOptions({ queryKey: ['agent-docs'], meta: { reads: resources.effectiveSettings('agents/') }, queryFn: () => listAgentDocs() })

export const imagePromptingQuery = (storeId?: string) => queryOptions({ queryKey: ['agent-docs', 'image-prompting', storeId ?? 'locked'], meta: { reads: resources.effectiveSettings('agents/') }, queryFn: () => getImagePrompting({ data: { storeId: storeId! } }), enabled: Boolean(storeId) })

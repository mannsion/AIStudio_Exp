import { research } from './research'
import { agentSelfToolset } from './self'
import { pluginToolsets } from '~/server/plugins/registry'
import type { Toolset } from './types'

/** Tool implementations by id; every catalog entry (lib/agents/catalog.ts) has one. */
export const toolsets: Record<string, Toolset> = Object.fromEntries([...pluginToolsets, research, agentSelfToolset].map((toolset) => [toolset.id, toolset]))

export type { Toolset, ToolsetContext } from './types'

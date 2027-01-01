import type { Toolset, ToolsetContext } from './types'

/**
 * Research: hand a question to the research agent. The tool itself is AI-only
 * and runs inside Conductor (infrastructure/conductor/server/agents/toolsets/research.ts,
 * on the model of Settings › Agents › Proxy agent · Research); the app supplies
 * only its words from the agent doc `toolsets/research`.
 */
const DOC = 'toolsets/research'

function describe(context: ToolsetContext): Record<string, string> {
  const toolset = context.catalog.toolsets.find((entry) => entry.id === 'research')
  return toolset?.tools.ask_research === true ? { ask_research: context.docs.render(DOC, 'Tool: ask_research', {}) } : {}
}

export const research: Toolset = { id: 'research', instructions: (context) => context.docs.render(DOC, 'Instructions', {}), conductor: { describe } }

import type { AgentDocSpec } from '~/lib/agent-docs/catalog'
import { scratchAgentDocs } from '../scratch/contracts/agent-docs'
import { scriptsAgentDocs } from '../scripts/contracts/agent-docs'

/** The Video plugin's agent document contracts: Scratch's and Scripts' Bit, their profiles and toolsets. */
export const videoAgentDocs: Record<string, AgentDocSpec> = { ...scratchAgentDocs, ...scriptsAgentDocs }

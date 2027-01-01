import type { AgentDocSpec } from '~/lib/agent-docs/catalog'
import { charactersAgentDocs } from '../characters/contracts/agent-docs'
import { imageEditAgentDocs } from '../image-edit/contracts/agent-docs'
import { modelStudioAgentDocs } from '../model-studio/contracts/agent-docs'
import { videoAgentDocs } from '../video/contracts/agent-docs'
import { soundAgentDocs } from '../sound/contracts/agent-docs'

/** The installed plugins' agent document contracts (their agents' profiles and toolsets). */
export const pluginAgentDocs: Readonly<Record<string, AgentDocSpec>> = { ...imageEditAgentDocs, ...modelStudioAgentDocs, ...videoAgentDocs, ...charactersAgentDocs, ...soundAgentDocs }

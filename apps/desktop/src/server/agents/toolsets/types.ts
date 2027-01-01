import type { AgentDocs } from '../../../lib/agent-docs/docs'
import type { ActiveImageInference } from '../../../lib/image-inference/config'
import type { AgentSubject } from '../subjects'
import type { AgentServices } from '../services'
import type { AgentToolContext } from '../tools'
import type { SubagentDeclaration } from '../../../../../../infrastructure/conductor/contracts/agents'

/**
 * A toolset is a group of tools any agent profile can be given (catalog in
 * lib/agents/catalog.ts). `register` runs when Conductor prepares a turn and
 * declares the toolset's workspace tools (useConfiguredTool); `instructions`
 * tell the model how to use them and join the profile's own rules. A toolset
 * whose tools are AI-only runs them inside Conductor (an agent plugin there):
 * it has no `register`, only `conductor.describe`, the tool descriptions from
 * the workspace's agent docs that go with the turn plan.
 */
export type ToolsetContext = AgentToolContext & {
  /** The agent profile running the turn. */
  profileId: string
  subject: AgentSubject
  services: AgentServices
  /** The profile's image engine for this turn, when one of its toolsets uses it (catalog `imageEngine`); null otherwise. */
  imageInference: ActiveImageInference | null
  /** Whether this turn's model takes pictures; a toolset that offers a picture-returning tool registers it only when this is set, and leaves it out of its rendered rules otherwise. */
  images: boolean
  /** The agent docs in effect this turn: toolsets take their instructions and tool descriptions from `toolsets/<id>`. */
  docs: AgentDocs
}

export type Toolset = {
  /** Matches an entry in TOOLSETS (lib/agents/catalog.ts). */
  id: string
  instructions?: (context: ToolsetContext) => string | Promise<string>
  register?: (context: ToolsetContext) => void
  conductor?: { describe: (context: ToolsetContext) => Record<string, string> }
  /** Helpers the agent hands tasks to during its turn (Conductor runs them on the turn's model); their tools are the toolset's tools with `agent` set. */
  subagents?: (context: ToolsetContext) => SubagentDeclaration[] | Promise<SubagentDeclaration[]>
  /**
   * The live window's `op: 'state'` refresh: a note for the agent when it stops while this toolset still has
   * unfinished work (a running task, a loop not yet at its count) so it keeps going instead of ending the turn;
   * null/'' when nothing is pending. The first toolset with a note wins.
   */
  pending?: (context: ToolsetContext) => string | null | Promise<string | null>
  /** The turn ended (completed, failed or stopped): work that belongs to the turn ends with it (a running loop or learn task). */
  finish?: (context: ToolsetContext) => Promise<void>
}

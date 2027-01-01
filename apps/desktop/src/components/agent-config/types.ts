import type { ComponentProps, ComponentType } from 'react'
import type { AgentPanelCommand } from '~/components/agent-chat/agent-panel'
import type { PictureSetupDialog } from '~/components/picture-setup'
import type { AgentSessionOverrides } from '~/lib/agents/overrides'
import type { PictureSetup, SetupLevel, SetupLevelRef } from '~/lib/picture-setup'

export type AgentRule = { id: string; text: string }
export type AgentOverrides = AgentSessionOverrides

/**
 * What the generic agent dialogs (`/agent`, `/sysprompt`, `/tools`, `/inspect`, `/rules`) need from the plugin that owns the agent:
 * which agent and which of its sessions to inspect (`agentInspector`), the session's current overrides and rules, and how
 * to save them. The save functions do the plugin's own storage and cache work; the dialogs refresh the inspector after.
 * Without `saveOverrides` a panel offers only the read-only views (`/agent`, `/inspect`); `/tools` and `/sysprompt` need it.
 */
export type AgentConfigOptions = {
  profileId: string
  /** The session (or any subject) the agent's State and overrides belong to. */
  subjectId: string
  /** The session's overrides now (`/sysprompt`, `/tools` and the session's section changes). */
  overrides?: AgentOverrides
  /** Saves the whole overrides object (a key set to undefined is removed). */
  saveOverrides?: (next: AgentOverrides) => Promise<unknown>
  /** The session's own rules, highest priority first (omit with `saveRules` for an agent without rules). */
  rules?: AgentRule[]
  saveRules?: (next: AgentRule[]) => Promise<unknown>
}

/** The picture setup a place's `/config` edits: the shared dialog over the chain of levels the place resolves through. */
export type StandardPictureSetup = Pick<ComponentProps<typeof PictureSetupDialog>, 'title' | 'description' | 'pinned' | 'groups' | 'hide' | 'scopes' | 'onScope'> & {
  /** The levels down to this place, top first (the app, the workspace, then the place's own). */
  levels: SetupLevel[]
  /** The level this place edits (the last of `levels`). */
  here: SetupLevelRef
  /** What this level sets itself (null: nothing). */
  value: PictureSetup | null
  /** Saves this level's own part (null: take everything back to inherit). */
  save: (next: PictureSetup | null) => Promise<void>
}

/** `standardAgentCommands` options: the agent's options, plus the place's picture setup (for `/config`) when it has one. */
export type StandardAgentOptions = AgentConfigOptions & {
  pictureSetup?: StandardPictureSetup
  /** A place whose `/config` draws its own levels (Make's session, folder or line): its dialog takes the `/config` slot, with its status chip under the model chip. Wins over `pictureSetup`. */
  configDialog?: { description: string; Dialog: ComponentType<DialogProps>; Status?: AgentPanelCommand['Status'] }
  /** Called after `/agent` changes this session's agent documents (promote, discard, edit), so the screen re-reads what it shows. */
  onChanged?: () => void
}

export type DialogProps = { open: boolean; onOpenChange: (open: boolean) => void }
export type AgentConfigDialogProps = DialogProps & { options: AgentConfigOptions }
export type { AgentPanelCommand }

export const inspectorKey = (options: Pick<AgentConfigOptions, 'profileId' | 'subjectId'>) => ['agent-inspector', options.profileId, options.subjectId] as const
export const selfKey = (options: Pick<AgentConfigOptions, 'profileId' | 'subjectId'>) => ['agent-self', options.profileId, options.subjectId] as const

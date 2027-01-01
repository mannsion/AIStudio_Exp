import { useQuery } from '@tanstack/react-query'
import { Clapperboard, X } from 'lucide-react'
import { memo, type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'
import { AgentPanel, type AgentPanelConfig } from '~/components/agent-chat/agent-panel'
import { standardAgentCommands } from '~/components/agent-config'
import type { AgentPanelCommand } from '~/components/agent-chat/agent-panel'
import { SettingsDialog } from '../page/settings-dialog'
import { scriptsCalls } from '../calls'
import { DriveCard } from './drive-card'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { usePluginHost } from '~/lib/plugins/host/context'
import { scriptsPage } from '../../../contracts/paths'
import type { ScriptsSummary } from '../../contracts/types'
import { scriptsListQuery } from '../queries'
import { useScripts } from '../state/hooks'
import { ScriptsProvider } from '../state/provider'
import { IDLE_MS, touchedAt, useFollowShow, watchTouches } from './follow'
import { SCRIPTS_DRAFT_EVENT, takePendingDraft } from './draft'
import { useScriptsFocus } from './focus'
import { SCRIPTS_PROFILE, useCurrentScriptsId } from './session-id'
import { INTRO_SUGGESTIONS } from './suggestions'
import { SCRIPTS_ACTIVITY_ICONS, SCRIPTS_TOOL_SUMMARIES } from './tool-views'

/**
 * The right dock of Video › Scripts: Bit, the assistant working the open script. It sits beside the page, not under its provider, so
 * it opens its own `ScriptsProvider` for the session the path names (the same view, selection and data the page has). Under the
 * header it is the shared agent panel with `/config` (the script's own Settings: engines, text encoder, preset, canvas) and the standard
 * commands (`/agent`, `/inspect`, `/tools`, `/sysprompt`). It publishes where the user is (`useScriptsFocus`) and the page
 * follows the agent's `show` once the user has left it alone.
 */

/** The panel's fixed parts; the commands and the follow hook are added per session. */
const SCRIPTS_PANEL: AgentPanelConfig = {
  profileId: SCRIPTS_PROFILE,
  activityIcons: SCRIPTS_ACTIVITY_ICONS,
  toolSummaries: SCRIPTS_TOOL_SUMMARIES,
  intro: {
    icon: Clapperboard,
    title: 'Scripts',
    text: 'Tell me the story. I\'ll write it as a script, draw everyone and everything it needs, and shoot it one take per shot. You review each take, change anything, and I rerun it.',
    suggestions: INTRO_SUGGESTIONS,
  },
  placeholder: 'Tell me a story, or ask for a drawing or a take…',
  hint: 'Enter to send · Shift+Enter for a new line',
  // what the drive does now, with a Stop that is there whether or not Bit has a turn running
  banner: DriveCard,
  // the chat's Stop stops everything of the script, not only the turn: the drive, every request waiting and all its work
  onStop: async (subjectId) => { await scriptsCalls.stopAll(subjectId) },
}

/** `/config`: the script's picture setups by job (the script's, each entity's own), its video and the script itself (the same dialog as the toolbar's Settings). */
const CONFIG_COMMAND: AgentPanelCommand = {
  name: 'config', description: 'Pictures (engines, models, LoRAs by job), video, canvas',
  Dialog: ({ open, onOpenChange }) => <SettingsDialog open={open} onOpenChange={onOpenChange} />,
}

/** The session worked on last, for the dock that has none open. */
const selectNewest = (list: ScriptsSummary[]) => list.reduce<ScriptsSummary | null>((newest, one) => !newest || one.updatedAt > newest.updatedAt ? one : newest, null)

/** The dock's frame: the header (title left, close right) and what goes under it. */
const DockFrame = memo(function DockFrame({ children }: { children: ReactNode }) {
  const host = usePluginHost()
  return <aside aria-label="Scripts assistant" className="flex h-full min-h-0 flex-col bg-card">
    <header className="inset-3d flex h-11 shrink-0 items-center gap-2 px-4">
      <h2 className="min-w-0 flex-1 truncate text-[13px] font-semibold">Assistant</h2>
      <Button variant="ghost" size="icon-sm" className="-mr-1.5" aria-label="Close the assistant" onClick={() => host.docks.toggle('right')}><X className="size-4" /></Button>
    </header>
    {children}
  </aside>
})

function Dock({ sessionId }: { sessionId: string }) {
  const { session, actions } = useScripts()
  const follow = useFollowShow()
  const overrides = session?.overrides ?? undefined
  useScriptsFocus()
  // the page follows the agent only while the user has left it alone
  useEffect(() => watchTouches(), [])
  // requests the page puts up ("Ask Bit to write the script") land in the composer; one put up while the dock was still opening is
  // taken when it mounts
  const [draft, setDraft] = useState<{ text: string; at: number } | null>(null)
  useEffect(() => {
    const waiting = takePendingDraft()
    if (waiting) setDraft({ text: waiting, at: Date.now() })
    const take = (event: Event) => {
      takePendingDraft()
      const text = (event as CustomEvent<unknown>).detail
      if (typeof text === 'string' && text.trim()) setDraft({ text, at: Date.now() })
    }
    window.addEventListener(SCRIPTS_DRAFT_EVENT, take)
    return () => window.removeEventListener(SCRIPTS_DRAFT_EVENT, take)
  }, [])

  const saveOverrides = useCallback((next: NonNullable<typeof overrides>) => actions.change({ type: 'overrides', overrides: next }), [actions])
  const config = useMemo<AgentPanelConfig>(() => ({
    ...SCRIPTS_PANEL,
    commands: [CONFIG_COMMAND, ...standardAgentCommands({ profileId: SCRIPTS_PROFILE, subjectId: sessionId, overrides, saveOverrides })],
    onActivityDone: (activity) => {
      if (activity.kind === 'show' && Date.now() - touchedAt() >= IDLE_MS) follow(activity.targetId)
    },
  }), [sessionId, overrides, saveOverrides, follow])
  return <DockFrame>
    <div className="min-h-0 flex-1"><AgentPanel key={sessionId} config={config} subjectId={sessionId} draft={draft} /></div>
  </DockFrame>
}

/** No script open (the home): what the assistant needs, and the way back to the script worked on last. */
function NoSession() {
  const host = usePluginHost()
  const newest = useQuery({ ...scriptsListQuery(), select: selectNewest })
  const last = newest.data ?? null
  return <div className="flex min-h-0 flex-1 items-center justify-center overflow-y-auto px-6 py-5">
    <EmptyState icon={Clapperboard} title="No script open" className="border-0 p-0"
      action={last
        ? <Button size="sm" className="max-w-64" title={`Open “${last.name}”`} onClick={() => void host.navigation.open(scriptsPage(last.id))}><span className="truncate">Open “{last.name}”</span></Button>
        : null}>
      Open a script to work with the assistant.
    </EmptyState>
  </div>
}

/** Right dock of Video › Scripts: Bit working the open script; without one it says what it needs. */
export function ScriptsAgentDock() {
  const sessionId = useCurrentScriptsId()
  if (!sessionId) return <DockFrame><NoSession /></DockFrame>
  return <ScriptsProvider key={sessionId} sessionId={sessionId}><Dock sessionId={sessionId} /></ScriptsProvider>
}

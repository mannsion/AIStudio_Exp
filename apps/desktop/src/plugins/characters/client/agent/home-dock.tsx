import { Bot, X } from 'lucide-react'
import { useAgentBusy } from '~/components/agent-chat/agent-panel'
import { Button } from '~/components/ui/button'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { CHARACTERS_PROFILE } from '../../contracts/targets'
import { CharactersBit } from './dock'

/** The right dock of the Characters page: Bit, the same conversation as in every studio. */
export function CharactersHomeDock() {
  const host = usePluginHost()
  const workspaceId = usePluginHostSelector((state) => state.workspace?.storeId ?? null)
  const busy = useAgentBusy(CHARACTERS_PROFILE, workspaceId ?? '')
  return <aside aria-label="Bit" className="flex h-full min-h-0 flex-col border-l border-border bg-card">
    <div className="flex h-10 shrink-0 items-center gap-2 border-b border-border px-3">
      <Bot className="size-3.5 text-primary" />
      <span className="flex-1 text-small font-medium">Bit{busy ? <span className="ml-1.5 inline-block size-1.5 animate-pulse rounded-full bg-primary align-middle" /> : null}</span>
      <Button variant="ghost" size="icon-sm" aria-label="Close Bit" onClick={() => host.docks.toggle('right')}><X className="size-3.5" /></Button>
    </div>
    <div className="min-h-0 flex-1"><CharactersBit /></div>
  </aside>
}

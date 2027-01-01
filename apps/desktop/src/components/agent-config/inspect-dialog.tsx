import { Lock, Search } from 'lucide-react'
import { useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'
import { Tabs } from '~/components/ui/tabs'
import { errorMessage } from '~/lib/format'
import { cn } from '~/lib/utils'
import { Modal } from '~/components/ui/modal'
import type { AgentConfigDialogProps, AgentConfigOptions } from './types'
import { useAgentInspection } from './use-inspector'

/**
 * /inspect: a read-only look at exactly what the agent sees this turn: the rendered system prompt (shipped vs this
 * session's override), the current State, its docs, and every tool with its enabled/locked state.
 */
const TABS = ['System prompt', 'State', 'Docs', 'Tools'] as const
const TAB_ITEMS = TABS.map((id) => ({ id, label: id }))

function Body({ options }: { options: AgentConfigOptions }) {
  const inspector = useAgentInspection(options)
  const [tab, setTab] = useState<(typeof TABS)[number]>('System prompt')
  if (!inspector.data) return inspector.isError ? <ErrorLine variant="inline" message={errorMessage(inspector.error)} /> : <LoadingLine what="the agent" className="text-small" />
  const data = inspector.data
  return <div className="flex min-h-0 flex-1 flex-col">
    <Tabs ariaLabel="Inspect" variant="segmented" value={tab} onChange={setTab} items={TAB_ITEMS} className="mb-2 self-start" />
    <div className="min-h-0 flex-1 overflow-y-auto">
      {tab === 'System prompt' ? <div className="space-y-2">
        <p className="text-[10px] text-muted-foreground">The whole system prompt the model gets: the agent's instructions{data.systemPrompt.override !== null ? ' (overridden for this session with /sysprompt)' : ''} and every toolset's rules. What changes each step is under State.</p>
        <pre className="whitespace-pre-wrap break-words font-mono text-[11px]">{data.systemPrompt.full}</pre>
      </div> : null}
      {tab === 'State' ? <pre className="whitespace-pre-wrap break-words font-mono text-[11px]">{data.state}</pre> : null}
      {tab === 'Docs' ? <ul className="space-y-3">{data.docs.map((doc) => <li key={doc.id}><p className="mb-1 font-mono text-[10px] text-muted-foreground">{doc.id}</p><pre className="whitespace-pre-wrap break-words font-mono text-[11px]">{doc.text}</pre></li>)}</ul> : null}
      {tab === 'Tools' ? <ul className="space-y-2">{data.tools.map((tool) => <li key={tool.name} className="rounded-md border border-border p-2">
        <div className="flex items-center gap-2 text-small">
          {tool.locked ? <Lock className="size-3 shrink-0 text-muted-foreground" /> : <span className={cn('size-2 shrink-0 rounded-full', tool.enabled ? 'bg-emerald-500' : 'bg-muted-foreground/40')} />}
          <span className="min-w-0 flex-1 truncate font-mono text-[11px]">{tool.name}</span>
          <span className="shrink-0 text-[10px] text-muted-foreground">{tool.locked ? 'always on' : tool.enabled ? 'on' : 'off this session'} · {tool.agent ? `${tool.agent}'s tool` : tool.toolset}</span>
        </div>
        <pre className="mt-1 whitespace-pre-wrap break-words font-mono text-[10px] text-muted-foreground">{tool.description}</pre>
      </li>)}</ul> : null}
    </div>
  </div>
}

export function InspectDialog({ options, open, onOpenChange }: AgentConfigDialogProps) {
  return <Modal width="lg" bodyClassName="flex flex-col px-5 py-4" open={open} onOpenChange={onOpenChange} icon={Search} title="Inspect the agent" description="Exactly what it reads this turn: instructions, State, docs and tools.">
    {options.subjectId ? <Body options={options} /> : null}
  </Modal>
}

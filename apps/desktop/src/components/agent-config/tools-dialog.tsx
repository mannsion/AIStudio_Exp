import { useQueryClient } from '@tanstack/react-query'
import { Lock, SlidersHorizontal } from 'lucide-react'
import { ErrorLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { cn } from '~/lib/utils'
import { Modal } from '~/components/ui/modal'
import { inspectorKey, type AgentConfigDialogProps, type AgentConfigOptions } from './types'
import { useAgentInspection } from './use-inspector'

/**
 * /tools: every tool of this session's toolsets, locked ones shown but not toggleable, and the rest switched off for this
 * session only (the overrides' `tools`).
 */
function Body({ options }: { options: AgentConfigOptions }) {
  const queryClient = useQueryClient()
  const inspector = useAgentInspection(options)
  if (!inspector.data) return inspector.isError ? <ErrorLine variant="inline" message={errorMessage(inspector.error)} /> : <LoadingLine what="the agent" className="text-small" />
  const byToolset = new Map<string, typeof inspector.data.tools>()
  // a subagent's own tools (a scout's) form their own group: only that subagent is offered them
  for (const tool of inspector.data.tools) { const group = tool.agent ? `${tool.agent} (subagent)` : tool.toolset; byToolset.set(group, [...(byToolset.get(group) ?? []), tool]) }
  async function toggle(name: string, enabled: boolean) {
    if (!options.saveOverrides) return
    const tools = { ...(options.overrides?.tools ?? {}), [name]: enabled }
    await options.saveOverrides({ ...options.overrides, tools })
    await queryClient.invalidateQueries({ queryKey: inspectorKey(options) })
  }
  return <div className="space-y-4">
    {[...byToolset.entries()].map(([toolset, tools]) => <section key={toolset}>
      <h3 className="mb-1.5 text-[10px] font-medium tracking-wide text-muted-foreground uppercase">{toolset}</h3>
      <ul className="space-y-1">{tools!.map((tool) => <li key={tool.name} className="flex items-center gap-2 rounded px-1.5 py-1 text-small">
        {tool.locked ? <Lock className="size-3 shrink-0 text-muted-foreground" /> : <input type="checkbox" aria-label={`${tool.name} on for this session`} checked={tool.enabled} onChange={(event) => void toggle(tool.name, event.target.checked)} className="size-3.5" />}
        <span className={cn('min-w-0 flex-1 truncate font-mono text-[11px]', !tool.enabled && !tool.locked && 'text-muted-foreground')}>{tool.name}</span>
        <span className="min-w-0 flex-[2] truncate text-[11px] text-muted-foreground" title={tool.description}>{tool.description}</span>
      </li>)}</ul>
    </section>)}
  </div>
}

export function ToolsDialog({ options, open, onOpenChange }: AgentConfigDialogProps) {
  return <Modal width="lg" open={open} onOpenChange={onOpenChange} icon={SlidersHorizontal} title="Tools" description="Turn tools off for this session; locked tools always stay on.">
    {options.subjectId ? <Body options={options} /> : null}
  </Modal>
}

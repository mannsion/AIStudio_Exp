import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { Bot, Lock, Pencil, Trash2, Upload } from 'lucide-react'
import { useMemo, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { LoadingLine } from '~/components/ui/empty-state'
import { Modal } from '~/components/ui/modal'
import { Tabs } from '~/components/ui/tabs'
import { Textarea } from '~/components/ui/textarea'
import { agentModelQuery } from '~/lib/agents/api'
import { sectionKey, type AgentPromotionTarget, type AgentSectionOverride } from '~/lib/agents/overrides'
import { discardAgentSection, getAgentSelf, promoteAgentSection, saveAgentSection } from '~/lib/agents/self-api'
import { errorMessage } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { usePolicies } from '~/lib/policies/context'
import { remember } from '~/store/app-store'
import { cn } from '~/lib/utils'
import { inspectorKey, selfKey, type AgentConfigDialogProps, type AgentConfigOptions } from './types'
import { useAgentInspection } from './use-inspector'

/**
 * /agent, "Built from": how this agent is built. Its model; its instructions in parts, each labelled with where it comes from
 * (shipped, the workspace's or the global document, or this session's change) with a link to that document in Settings and an
 * edit for this session; its tools with their descriptions and on/off for this session; and the changes this session made to
 * its documents (the user's and the agent's own `revise_self`), each promoted to the workspace or the global document, or discarded.
 * The data comes from the agent's self-description (`lib/agents/self-api`); the tools from the inspector the other dialogs use.
 */

type Tab = 'instructions' | 'tools' | 'changes'

/** Opens an agent document in Settings: the settings page selects it when it opens. */
function openDocument(scope: 'global' | 'workspace', doc: string) {
  remember(`settings-engine.${scope}.document`, `agents/${doc}`)
}

const SOURCE_LABEL = { shipped: 'Shipped', workspace: 'Workspace', global: 'Global', session: 'This session' } as const
const SOURCE_STYLE = {
  shipped: 'bg-muted text-muted-foreground',
  workspace: 'bg-primary/12 text-primary',
  global: 'bg-primary/12 text-primary',
  session: 'bg-amber-500/15 text-amber-700 dark:text-amber-400',
} as const

/** The settings page a part's document is edited in: the workspace's own copy, else the global one. */
const scopeOf = (source: keyof typeof SOURCE_LABEL): 'global' | 'workspace' => source === 'workspace' ? 'workspace' : 'global'

function Body({ options, onOpenChange, onChanged }: { options: AgentConfigOptions; onOpenChange: (open: boolean) => void; onChanged?: () => void }) {
  const queryClient = useQueryClient()
  const policies = usePolicies()
  const model = useQuery(agentModelQuery(options.profileId, policies))
  const inspector = useAgentInspection(options)
  const self = useQuery({
    queryKey: selfKey(options),
    queryFn: () => getAgentSelf({ data: { profileId: options.profileId, subjectId: options.subjectId } }),
  })
  const action = useAction()
  const [tab, setTab] = useState<Tab>('instructions')
  const [editing, setEditing] = useState<{ key: string; text: string } | null>(null)

  const parts = self.data?.systemPrompt ?? []
  const changes = self.data?.revisions ?? []
  const tabItems = useMemo(() => [
    { id: 'instructions' as const, label: 'Instructions' },
    { id: 'tools' as const, label: 'Tools' },
    { id: 'changes' as const, label: changes.length ? `Changes · ${changes.length}` : 'Changes' },
  ], [changes.length])

  /** Re-reads what the dialog and the screen show after an agent document changed. */
  async function changed() {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: selfKey(options) }),
      queryClient.invalidateQueries({ queryKey: inspectorKey(options) }),
    ])
    onChanged?.()
  }

  async function saveSection(doc: string, section: string, text: string) {
    await action.run(async () => {
      await saveAgentSection({ data: { profileId: options.profileId, subjectId: options.subjectId, doc, section, text } })
      setEditing(null)
      await changed()
    })
  }

  async function promote(change: Pick<AgentSectionOverride, 'doc' | 'section'>, to: AgentPromotionTarget) {
    await action.run(async () => {
      await promoteAgentSection({ data: { profileId: options.profileId, subjectId: options.subjectId, doc: change.doc, section: change.section, target: to } })
      await changed()
    })
  }

  async function discard(change: Pick<AgentSectionOverride, 'doc' | 'section'>) {
    await action.run(async () => {
      await discardAgentSection({ data: { profileId: options.profileId, subjectId: options.subjectId, doc: change.doc, section: change.section } })
      await changed()
    })
  }

  async function toggleTool(name: string, enabled: boolean) {
    const save = options.saveOverrides
    if (!save) return
    await action.run(async () => {
      await save({ ...options.overrides, tools: { ...(options.overrides?.tools ?? {}), [name]: enabled } })
      await queryClient.invalidateQueries({ queryKey: inspectorKey(options) })
    })
  }

  const modelLine = model.data?.ok ? `${model.data.provider} · ${model.data.model}` : model.data?.error ?? 'Checking the agent model…'

  return <div className="flex min-h-0 flex-1 flex-col">
    <div className="mb-3 flex items-center gap-2 text-small">
      <span className="shrink-0 text-muted-foreground">Model</span>
      <span className="min-w-0 flex-1 truncate" title={modelLine}>{modelLine}</span>
      <Link to="/settings/$section" params={{ section: 'agents' }} onClick={() => onOpenChange(false)} className="shrink-0 text-primary underline-offset-2 hover:underline">Change in Agents</Link>
    </div>
    <ErrorLine variant="inline" message={action.error} className="mb-2" />
    <Tabs ariaLabel="How this agent is built" variant="segmented" value={tab} onChange={setTab} items={tabItems} className="mb-2 self-start" />
    <div className="min-h-0 flex-1 overflow-y-auto">
      {self.isPending ? <LoadingLine what="the agent" className="text-small" /> : null}
      {self.isError ? <ErrorLine variant="inline" message={errorMessage(self.error)} /> : null}

      {self.data && tab === 'instructions' ? <ol className="space-y-2">
        {parts.map((part) => {
          const key = sectionKey(part)
          const isEditing = editing?.key === key
          return <li key={key} className="rounded-md border border-border p-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="min-w-0 flex-1 truncate text-small font-medium">{part.section}</span>
              <span className={cn('shrink-0 rounded-full px-2 py-px text-[10px] font-medium', SOURCE_STYLE[part.source])}>{SOURCE_LABEL[part.source]}</span>
            </div>
            <div className="mt-0.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
              <span className="font-mono">{part.doc}</span>
              <Link to="/settings/$section" params={{ section: scopeOf(part.source) }} onClick={() => { openDocument(scopeOf(part.source), part.doc); onOpenChange(false) }}
                className="text-primary underline-offset-2 hover:underline">Open in {scopeOf(part.source) === 'workspace' ? 'Workspace' : 'Global'} settings</Link>
            </div>
            {isEditing ? <div className="mt-2 space-y-2">
              <Textarea value={editing.text} onChange={(event) => setEditing({ key, text: event.target.value })} rows={8} aria-label={`Text of ${part.section} for this session`} className="min-h-40 resize-y font-mono text-[11px]" />
              <div className="flex justify-end gap-1.5">
                <Button size="xs" variant="ghost" disabled={action.busy} onClick={() => setEditing(null)}>Cancel</Button>
                <Button size="xs" disabled={action.busy || editing.text === part.text || !editing.text.trim()} onClick={() => void saveSection(part.doc, part.section, editing.text)}>Save for this session</Button>
              </div>
            </div> : <>
              <pre className="mt-2 max-h-56 overflow-auto rounded bg-muted/50 p-2 font-mono text-[11px] whitespace-pre-wrap break-words">{part.text}</pre>
              <div className="mt-1.5 flex justify-end">
                <Button size="xs" variant="ghost" disabled={action.busy || editing !== null} onClick={() => setEditing({ key, text: part.text })}><Pencil className="size-3" />Edit for this session</Button>
              </div>
            </>}
          </li>
        })}
      </ol> : null}

      {self.data && tab === 'tools' ? <ToolList options={options} busy={action.busy} onToggle={toggleTool} loading={inspector.isPending} error={inspector.isError ? errorMessage(inspector.error) : null} tools={inspector.data?.tools ?? []} /> : null}

      {self.data && tab === 'changes' ? changes.length ? <ul className="space-y-2">
        {changes.map((change) => <li key={sectionKey(change)} className="rounded-md border border-border p-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="min-w-0 flex-1 truncate text-small font-medium">{change.section}</span>
            <span className="shrink-0 font-mono text-[10px] text-muted-foreground">{change.doc}</span>
          </div>
          <p className="mt-0.5 text-[11px] text-muted-foreground">
            {change.by === 'agent' ? 'Changed by the agent' : 'Changed by you'}{change.why ? ` · ${change.why}` : ''} · {new Date(change.at).toLocaleString()}
          </p>
          <pre className="mt-1.5 max-h-40 overflow-auto rounded bg-muted/50 p-2 font-mono text-[11px] whitespace-pre-wrap break-words">{change.text}</pre>
          <div className="mt-2 flex flex-wrap gap-1.5">
            <Button size="xs" variant="outline" disabled={action.busy} onClick={() => void promote(change, 'workspace')}><Upload className="size-3" />Promote to workspace</Button>
            <Button size="xs" variant="outline" disabled={action.busy} onClick={() => void promote(change, 'global')}><Upload className="size-3" />Promote to global</Button>
            <Button size="xs" variant="ghost" className="text-destructive hover:bg-destructive/10 hover:text-destructive" disabled={action.busy} onClick={() => void discard(change)}><Trash2 className="size-3" />Discard</Button>
          </div>
        </li>)}
      </ul> : <p className="text-small text-muted-foreground">No changes in this session. When the agent or you change one of its documents here, it shows here until you promote it or discard it.</p> : null}
    </div>
  </div>
}

/** The tools this session has, grouped by their toolset (a subagent's own tools under the subagent), each with its description and on/off. */
function ToolList({ options, busy, onToggle, loading, error, tools }: {
  options: AgentConfigOptions; busy: boolean; onToggle: (name: string, enabled: boolean) => void; loading: boolean; error: string | null
  tools: { name: string; description: string; toolset: string; agent?: string | null; enabled: boolean; locked: boolean }[]
}) {
  if (loading) return <LoadingLine what="the tools" className="text-small" />
  if (error) return <ErrorLine variant="inline" message={error} />
  const byGroup = new Map<string, typeof tools>()
  for (const tool of tools) { const group = tool.agent ? `${tool.agent} (subagent)` : tool.toolset; byGroup.set(group, [...(byGroup.get(group) ?? []), tool]) }
  return <div className="space-y-4">
    <p className="text-[11px] text-muted-foreground">Turn a tool off for this session only. Locked tools always stay on.</p>
    {[...byGroup.entries()].map(([group, items]) => <section key={group}>
      <h3 className="mb-1.5 text-[10px] font-medium tracking-wide text-muted-foreground uppercase">{group}</h3>
      <ul className="space-y-1.5">{items.map((tool) => <li key={tool.name} className="rounded-md border border-border px-2.5 py-2">
        <div className="flex items-center gap-2 text-small">
          {tool.locked || !options.saveOverrides
            ? <Lock className="size-3 shrink-0 text-muted-foreground" aria-label={tool.locked ? 'Always on' : 'Read only'} />
            : <input type="checkbox" aria-label={`${tool.name} on for this session`} checked={tool.enabled} disabled={busy} onChange={(event) => void onToggle(tool.name, event.target.checked)} className="size-3.5" />}
          <span className={cn('min-w-0 flex-1 truncate font-mono text-[11px]', !tool.enabled && !tool.locked && 'text-muted-foreground')}>{tool.name}</span>
          <span className="shrink-0 text-[10px] text-muted-foreground">{tool.locked ? 'always on' : tool.enabled ? 'on' : 'off this session'}</span>
        </div>
        <p className="mt-1 text-[11px] leading-relaxed whitespace-pre-line text-muted-foreground">{tool.description}</p>
      </li>)}</ul>
    </section>)}
  </div>
}

/** /agent: how this agent is built, with its session's changes. */
export function AgentDialog({ options, open, onOpenChange, onChanged }: AgentConfigDialogProps & { onChanged?: () => void }) {
  return <Modal width="2xl" open={open} onOpenChange={onOpenChange} icon={Bot} title="How this agent is built"
    description="Its model, the instructions it follows, its tools, and what this session has changed. Changes apply to this session only until you promote them." bodyClassName="flex min-h-0 flex-col px-5 py-4">
    {options.subjectId ? <Body options={options} onOpenChange={onOpenChange} onChanged={onChanged} /> : null}
  </Modal>
}

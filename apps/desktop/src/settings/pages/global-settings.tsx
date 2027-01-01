import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'
import { ArrowDownToLine, ArrowUpRight, ChevronRight, Lock, RotateCcw, SlidersHorizontal, Upload } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'
import { SettingsDocumentEditor } from '~/components/settings-engine/document-editor'
import { SettingsExport } from '~/components/settings-engine/export-settings'
import { clearSettingsDrafts } from '~/store/settings-drafts'
import { settingPresentation } from '~/components/settings-engine/editor-model'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { Tabs } from '~/components/ui/tabs'
import { applyGlobalSettingsToWorkspaces, promoteWorkspaceSettings, restoreSettings, settingsListQuery } from '~/lib/settings-engine/api'
import type { SettingsScope } from '~/lib/settings-engine/types'
import { cn } from '~/lib/utils'
import { useRemembered } from '~/store/app-store'
import { useCatalog } from '~/lib/catalog/context'
import { workspaceQuery } from '~/lib/workspace'
import { workspaceSessionQuery } from '~/lib/workspaces/api'
import { WorkspaceOptions } from './workspace-options'
import { plural, errorMessage } from '~/lib/format'
import { ErrorLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'

/**
 * Settings › Global settings / Workspace settings: one page, a scope switch (Global | This workspace) at the left of
 * its toolbar. In the order you edit things:
 * - Agent content: what agents are told (agent, tool, engine and preset documents and the shared session text), each
 *   in the guided editor that keeps its contract (agent-doc-editor.tsx).
 * - Global scope also lists Workspace defaults (what new and inheriting workspaces start with), Preferences (links
 *   to the dedicated settings pages) and Advanced (collapsed), the application's developer documents, read-only
 *   until "Edit anyway".
 * - Workspace scope instead has a Workspace group: "Workspace options" (plugins, content, tree spacing, tab
 *   overrides, moved from the former Settings › Workspace page) plus the workspace's own `workspace/settings` and
 *   `workspace/creation` documents.
 */

type Item = { id: string; title: string; inherited: boolean; conflicts: number }
type Entry = Item & { presets: Item[] }

const AGENT_GROUPS = ['Agents', 'Tools', 'Engines', 'Shared'] as const
const PREFERENCES: [string, string][] = [['general', 'General'], ['appearance', 'Appearance'], ['editor', 'Editor'], ['tabs', 'Tabs'], ['providers', 'AI Providers'], ['agents', 'Agents']]
/** Collapsed until opened. */
const CLOSED_BY_DEFAULT = new Set(['Advanced'])

const WORKSPACE_OPTIONS_ID = 'workspace:options'

export function GlobalSettingsPage() {
  return <ScopedSettingsPage scope="global" />
}

export function WorkspaceSettingsPage() {
  return <ScopedSettingsPage scope="workspace" />
}

export function ScopedSettingsPage({ scope }: { scope: SettingsScope }) {
  const catalog = useCatalog()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const session = useQuery(workspaceSessionQuery)
  const active = session.data?.active ?? null
  const workspace = useQuery({ ...workspaceQuery, enabled: scope === 'workspace' })
  const storeId = active?.storeId
  const documents = useQuery(settingsListQuery(scope, scope === 'workspace' ? storeId : undefined))
  const [selected, select] = useRemembered(scope === 'global' ? 'settings-engine.global.document' : 'settings-engine.workspace.document', scope === 'global' ? 'agents/session' : WORKSPACE_OPTIONS_ID)
  const [restoreOpen, setRestoreOpen] = useState(false)
  const [applyOpen, setApplyOpen] = useState(false)
  const [promoteOpen, setPromoteOpen] = useState(false)
  const [restored, setRestored] = useState(0)
  const [toggledState, rememberToggled] = useRemembered(scope === 'global' ? 'settings-engine.global.collapsed' : 'settings-engine.workspace.collapsed', '{}')
  const toggled = useMemo<Record<string, boolean>>(() => { try { return JSON.parse(toggledState) } catch { return {} } }, [toggledState])
  const isOpen = (key: string) => !(toggled[key] ?? CLOSED_BY_DEFAULT.has(key))
  const toggle = (key: string) => {
    const closed = isOpen(key)
    const next = { ...toggled }
    if (closed === CLOSED_BY_DEFAULT.has(key)) delete next[key]; else next[key] = closed
    rememberToggled(JSON.stringify(next))
  }

  const tree = useMemo(() => {
    const agentContent = new Map<string, Entry[]>(AGENT_GROUPS.map((group) => [group, []]))
    const workspaceDefaults: Item[] = []
    const advanced: Item[] = []
    const presets: Item[] = []
    for (const document of documents.data ?? []) {
      const { title, group } = settingPresentation(document, catalog)
      const item = { id: document.id, title, inherited: document.inherited, conflicts: document.conflicts.length }
      if (group === 'Workspace defaults') workspaceDefaults.push(item)
      else if (group === 'Presets') presets.push(item)
      else if (document.id.startsWith('agents/')) (agentContent.get(group) ?? agentContent.set(group, []).get(group)!).push({ ...item, presets: [] })
      else advanced.push(item)
    }
    // each preset under its engine: agents/engines/<engine>/<preset>
    const engines = agentContent.get('Engines')!
    for (const preset of presets) {
      const engine = engines.find((entry) => preset.id.startsWith(`${entry.id}/`))
      if (engine) engine.presets.push(preset); else engines.push({ ...preset, presets: [] })
    }
    const byTitle = (a: Item, b: Item) => a.title.localeCompare(b.title)
    for (const entries of agentContent.values()) { entries.sort(byTitle); for (const entry of entries) entry.presets.sort(byTitle) }
    return { agentContent: [...agentContent].filter(([, entries]) => entries.length), workspaceDefaults: workspaceDefaults.sort(byTitle), advanced: advanced.sort(byTitle) }
  }, [documents.data, catalog])

  const ids = new Set(documents.data?.map((item) => item.id))
  const defaultId = scope === 'workspace' ? WORKSPACE_OPTIONS_ID : (tree.agentContent[0]?.[1][0]?.id ?? documents.data?.[0]?.id)
  const activeId = selected === WORKSPACE_OPTIONS_ID ? (scope === 'workspace' ? WORKSPACE_OPTIONS_ID : defaultId) : ids.has(selected) ? selected : defaultId
  const locked = scope === 'global' && Boolean(activeId && tree.advanced.some((item) => item.id === activeId))
  const conflictCount = documents.data?.reduce((total, document) => total + document.conflicts.length, 0) ?? 0

  async function refresh() {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ['settings-engine'] }),
      queryClient.invalidateQueries({ queryKey: ['app-settings'] }),
      queryClient.invalidateQueries({ queryKey: ['workspace'] }),
      queryClient.invalidateQueries({ queryKey: ['agent-docs'] }),
      queryClient.invalidateQueries({ queryKey: ['app-catalog'] }),
      queryClient.invalidateQueries({ queryKey: ['policies'] }),
      queryClient.invalidateQueries({ queryKey: ['service-connections'] }),
      queryClient.invalidateQueries({ queryKey: ['setup'] }),
    ])
  }

  /** A document row; `leading` (an expand control or an icon) sits before its name, outside the row's button. */
  const document = (item: Item, depth = 0, leading?: ReactNode) => <div key={item.id} className={cn('flex h-6 w-full items-center gap-1.5 rounded-sm pr-1.5 text-foreground/85 hover:bg-accent/40', depth ? 'pl-1' : 'pl-1.5', activeId === item.id && 'bg-accent text-accent-foreground')}>
    {leading}
    <button type="button" role="treeitem" title={scope === 'workspace' && item.inherited ? 'Using Global settings' : item.title} onClick={() => select(item.id)} aria-current={activeId === item.id ? 'page' : undefined} className="flex h-full min-w-0 flex-1 items-center gap-1.5 text-left">
      <span className={cn('min-w-0 flex-1 truncate', scope === 'workspace' && item.inherited && !item.conflicts && 'text-muted-foreground')}>{item.title}</span>
      <Status item={item} scope={scope} />
    </button>
  </div>

  const workspaceName = workspace.data?.name
  const noWorkspace = scope === 'workspace' && !active

  return <div className="flex h-full min-h-0 flex-col">
    <div className="flex h-8 shrink-0 items-center gap-1 border-b border-border px-2">
      <ScopeSwitch scope={scope} canOpenWorkspace={Boolean(active)} />
      {scope === 'global'
        ? <span className="mr-auto min-w-0 truncate text-small text-muted-foreground" title="Agent content, workspace defaults and application settings live in the global store. Workspaces inherit agent content and workspace defaults until they save their own overrides.">Saved in the global store · workspaces inherit these until they override them</span>
        : <span className="mr-auto min-w-0 truncate text-small text-muted-foreground">{workspaceName ? `“${workspaceName}” uses Global settings until you customize a document here` : 'No workspace is open'}</span>}
      {conflictCount ? <span className="text-small text-destructive">{plural(conflictCount, 'conflict')}</span> : null}
      {scope === 'global' ? <>
        <Button size="xs" variant="ghost" disabled={documents.isPending} onClick={() => setRestoreOpen(true)}><RotateCcw className="size-3" />Restore shipped defaults</Button>
        <Button size="xs" variant="ghost" disabled={!documents.data || conflictCount > 0} onClick={() => setApplyOpen(true)}><ArrowDownToLine className="size-3" />Apply to all workspaces</Button>
        <SettingsExport scope="global" compact />
      </> : noWorkspace ? null : <>
        <Button size="xs" variant="ghost" disabled={documents.isPending} onClick={() => setRestoreOpen(true)}><RotateCcw className="size-3" />Restore global defaults</Button>
        <Button size="xs" variant="ghost" disabled={!documents.data || conflictCount > 0} onClick={() => setPromoteOpen(true)}><Upload className="size-3" />Promote to global defaults</Button>
        <SettingsExport scope="workspace" compact />
      </>}
    </div>
    {noWorkspace ? <div className="flex flex-1 flex-col items-center justify-center gap-3 p-6 text-center">
      <p className="text-small text-muted-foreground">Open a workspace to change its settings.</p>
      <Button size="sm" variant="outline" onClick={() => void navigate({ to: '/settings/$section', params: { section: 'global' } })}>Go to Global settings</Button>
    </div> : <>
      {documents.isError ? <ErrorLine variant="banner" message={errorMessage(documents.error)} onRetry={() => void documents.refetch()} className="m-3" /> : null}
      {documents.isPending ? <LoadingLine what="settings" className="p-3 text-small" /> : activeId ? <div className="grid min-h-0 flex-1 grid-cols-1 grid-rows-[minmax(0,14rem)_minmax(0,1fr)] lg:grid-cols-[16rem_minmax(0,1fr)] lg:grid-rows-1">
        <nav role="tree" aria-label={scope === 'global' ? 'Global settings' : 'Workspace settings'} className="min-h-0 overflow-auto border-b border-border px-1 pb-2 text-small lg:border-r lg:border-b-0">
          <Heading>Agent content</Heading>
          {tree.agentContent.map(([group, entries]) => <Group key={group} label={group} open={isOpen(group)} onToggle={() => toggle(group)} alert={entries.some((entry) => entry.conflicts || entry.presets.some((preset) => preset.conflicts))}>
            {entries.map((entry) => entry.presets.length
              ? <div key={entry.id} role="treeitem" aria-expanded={isOpen(entry.id)} aria-label={entry.title}>
                {document(entry, 1, <button type="button" aria-label={isOpen(entry.id) ? `Collapse ${entry.title}` : `Expand ${entry.title}`} title={plural(entry.presets.length, 'preset')}
                  onClick={() => toggle(entry.id)} className="-ml-0.5 grid size-4 shrink-0 place-items-center rounded-sm text-muted-foreground hover:text-foreground">
                  <ChevronRight className={cn('size-3 transition-transform', isOpen(entry.id) && 'rotate-90')} />
                </button>)}
                {isOpen(entry.id) ? <div role="group" className="ml-[9px] border-l border-muted-foreground/35 pl-1.5">{entry.presets.map((preset) => document(preset))}</div> : null}
              </div>
              : document(entry, entries.some((item) => item.presets.length) ? 1 : 0, entries.some((item) => item.presets.length) ? <span className="size-4 shrink-0" /> : undefined))}
          </Group>)}
          {scope === 'global' ? <>
            <Heading>Workspace defaults</Heading>
            {tree.workspaceDefaults.map((item) => document(item))}
            <Heading>Preferences</Heading>
            {PREFERENCES.map(([section, label]) => <button key={section} type="button" onClick={() => void navigate({ to: '/settings/$section', params: { section } })}
              className="flex h-6 w-full items-center gap-1.5 rounded-sm px-1.5 text-left text-foreground/85 hover:bg-accent/40">
              <span className="min-w-0 flex-1 truncate">{label}</span>
              <ArrowUpRight className="size-3 shrink-0 text-muted-foreground" />
            </button>)}
            <div className="mt-3 border-t border-border pt-1">
              <Group label="Advanced" open={isOpen('Advanced')} onToggle={() => toggle('Advanced')} alert={tree.advanced.some((item) => item.conflicts)}
                hint="The application's developer documents. AIStudio's code depends on their exact shape; they open read-only.">
                {tree.advanced.map((item) => document(item, 0, <Lock className="size-3 shrink-0 text-muted-foreground/70" />))}
              </Group>
            </div>
          </> : <>
            <Heading>Workspace</Heading>
            <div key={WORKSPACE_OPTIONS_ID} className={cn('flex h-6 w-full items-center gap-1.5 rounded-sm pl-1.5 pr-1.5 text-foreground/85 hover:bg-accent/40', activeId === WORKSPACE_OPTIONS_ID && 'bg-accent text-accent-foreground')}>
              <button type="button" role="treeitem" title="Plugins, content, tree spacing and tab overrides" onClick={() => select(WORKSPACE_OPTIONS_ID)} aria-current={activeId === WORKSPACE_OPTIONS_ID ? 'page' : undefined} className="flex h-full min-w-0 flex-1 items-center gap-1.5 text-left">
                <SlidersHorizontal className="size-3 shrink-0 text-muted-foreground" />
                <span className="min-w-0 flex-1 truncate">Workspace options</span>
              </button>
            </div>
            {tree.workspaceDefaults.map((item) => document(item))}
          </>}
        </nav>
        <div className="min-h-0 min-w-0 overflow-hidden">
          {activeId === WORKSPACE_OPTIONS_ID ? <WorkspaceOptions /> : <SettingsDocumentEditor key={`${restored}:${activeId}`} scope={scope} id={activeId} locked={locked} />}
        </div>
      </div> : null}
    </>}
    <ConfirmDialog open={restoreOpen} onOpenChange={setRestoreOpen}
      title={scope === 'global' ? 'Restore all shipped defaults?' : 'Restore global defaults?'}
      description={scope === 'global' ? 'Replace every global settings document with the versions shipped on disk. Unsaved global drafts will be discarded.' : 'Remove this workspace\'s settings and instruction overrides and discard its unsaved settings drafts. Its assets and conversations are kept.'}
      confirmLabel="Restore defaults"
      onConfirm={async () => { await restoreSettings({ data: scope === 'global' ? { scope: 'global' } : { scope: 'workspace', storeId } }); clearSettingsDrafts(scope, storeId); await refresh(); setRestored((value) => value + 1) }} />
    {scope === 'global'
      ? <ConfirmDialog open={applyOpen} onOpenChange={setApplyOpen} title="Apply global defaults to all workspaces?" description="Replace workspace preferences and agent document overrides with the current global defaults. Open workspaces update now; other workspaces update the next time they open. Application credentials stay in the private secrets." confirmLabel="Apply defaults" onConfirm={async () => { await applyGlobalSettingsToWorkspaces({ data: {} }); await refresh() }} />
      : <ConfirmDialog open={promoteOpen} onOpenChange={setPromoteOpen} title="Promote workspace settings to global defaults?" description="Use this workspace's preferences and instructions as the global defaults. App-only settings and credentials are not copied. Other workspace overrides remain until explicitly reset." confirmLabel="Promote defaults" onConfirm={async () => { if (!storeId) throw new Error('The workspace was closed.'); await promoteWorkspaceSettings({ data: { storeId } }); await refresh() }} />}
  </div>
}

const SCOPE_TABS = [{ id: 'global', label: 'Global' }, { id: 'workspace', label: 'This workspace' }] as const

function ScopeSwitch({ scope, canOpenWorkspace }: { scope: SettingsScope; canOpenWorkspace: boolean }) {
  const navigate = useNavigate()
  return <div className="mr-2" title={canOpenWorkspace ? undefined : 'Open a workspace first'}>
    <Tabs variant="segmented" ariaLabel="Settings scope" value={scope} onChange={(next) => void navigate({ to: '/settings/$section', params: { section: next } })}
      items={SCOPE_TABS.map((item) => item.id === 'workspace' ? { ...item, disabled: !canOpenWorkspace } : item)} />
  </div>
}

function Heading({ children }: { children: ReactNode }) {
  return <div className="mt-2 flex h-6 items-center px-1.5 text-[11px] font-medium tracking-wide text-muted-foreground/80 uppercase">{children}</div>
}

function Group({ label, open, onToggle, alert, hint, children }: { label: string; open: boolean; onToggle: () => void; alert: boolean; hint?: string; children: ReactNode }) {
  return <div role="treeitem" aria-expanded={open} aria-label={label}>
    <button type="button" onClick={onToggle} title={hint} className="flex h-6 w-full items-center gap-1 rounded-sm px-1 text-left font-medium text-muted-foreground hover:bg-accent/40 hover:text-foreground">
      <ChevronRight className={cn('size-3 shrink-0 transition-transform', open && 'rotate-90')} />
      <span className="truncate">{label}</span>
      {!open && alert ? <span className="ml-auto size-1.5 shrink-0 rounded-full bg-destructive" /> : null}
    </button>
    {open ? <div role="group" className="ml-[9px] border-l border-muted-foreground/35 pl-1.5">{children}</div> : null}
  </div>
}

/** Conflicts, else whether the document differs from the shipped/global default. */
function Status({ item, scope }: { item: Item; scope: SettingsScope }) {
  if (item.conflicts) return <span className="rounded-sm bg-destructive/10 px-1 text-[10px] text-destructive" aria-label={`${item.conflicts} conflicts`}>{item.conflicts}</span>
  return !item.inherited ? <span className="size-1.5 shrink-0 rounded-full bg-primary" title={scope === 'workspace' ? 'Customized here' : 'Customized'} /> : null
}

import { resources } from '~/lib/events/resources'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { FolderInput, FolderOpen, HardDrive, Lock, LockOpen, LoaderCircle, MoreHorizontal, Plus, RefreshCw, ShieldCheck, Trash2, X } from 'lucide-react'
import { type ReactNode, useEffect, useRef, useState } from 'react'
import { CopyPathButton } from '~/components/storage/path-field'
import { Button } from '~/components/ui/button'
import { cn } from '~/lib/utils'
import { APP_SCOPE, workspaceScoped } from '~/lib/query-scope'
import { rememberedTabWorkspace, rememberTabWorkspace } from '~/lib/session/tab-session'
import { GateHold } from '~/components/startup/boot-cover'
import { workspaceQuery } from '~/lib/workspace'
import type { WorkspaceEntry } from '~/lib/storage/types'
import { DeleteWorkspaceDialog } from './delete-workspace'
import { CreateWorkspaceForm } from './create-workspace'
import { UnlockField } from './unlock-field'
import { AddExistingDialog, WorkspaceFoldersDialog } from './workspace-folders'
import {
  autoOpenWorkspace, forgetWorkspace, getMirrorableWorkspaces, mirrorWorkspace, openWorkspace, refreshWorkspace,
  unlockWorkspace, workspaceSessionQuery,
} from '~/lib/workspaces/api'
import { errorMessage } from '~/lib/format'
import { ErrorLine } from '~/components/ui/alert'

export { WorkspacePluginChoices } from './plugin-choices'

/** Workspace data is per workspace: drop the previous workspace's cached data; app-scoped state stays. */
export function useWorkspaceSwitch() {
  const queryClient = useQueryClient()
  return async () => {
    // Only the previous workspace's data goes; app-level state stays mounted and is refreshed in place. The route
    // is the center's concern: it returns to the opened workspace's last tab (components/layout/center-tabs.tsx).
    queryClient.removeQueries({ predicate: workspaceScoped })
    await queryClient.invalidateQueries({ queryKey: ['workspace-session'] })
  }
}

function Screen({ children }: { children: ReactNode }) {
  return <div className="flex h-dvh w-full items-center justify-center overflow-auto bg-background p-6 text-foreground">
    <div className="w-full max-w-md">
      <p className="mb-6 flex items-center justify-center gap-2 text-small tracking-widest text-primary uppercase"><ShieldCheck className="size-4" />AIStudio</p>
      {children}
      <Link to="/settings/$section" params={{ section: 'global' }} className="mt-4 block text-center text-small text-muted-foreground underline">App settings</Link>
    </div>
  </div>
}

type Mode = { kind: 'list' } | { kind: 'create' }

const itemClass = 'flex cursor-default items-center gap-2 rounded px-2 py-1.5 outline-none data-highlighted:bg-accent'

function LockIcon({ lock }: { lock?: 'locked' | 'unlocked' }) {
  if (!lock) return null
  const Icon = lock === 'locked' ? Lock : LockOpen
  return <Icon className="size-3 shrink-0 text-muted-foreground" aria-label={lock === 'locked' ? 'Has a password' : 'Has a password, unlocked in this browser'} />
}

function WorkspaceRow({ workspace, lock, onChanged }: { workspace: WorkspaceEntry; lock?: 'locked' | 'unlocked'; onChanged: () => Promise<void> }) {
  const [busy, setBusy] = useState<'open' | 'refresh' | 'forget' | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [folders, setFolders] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [asking, setAsking] = useState(false)
  const ready = workspace.state === 'ready'
  async function run(kind: 'open' | 'refresh' | 'forget', action: () => Promise<unknown>) {
    setBusy(kind); setError(null)
    try { await action(); await onChanged() } catch (cause) {
      const message = errorMessage(cause)
      // Another browser locked it meanwhile: ask for the password here too.
      if (kind === 'open' && message.includes('has a password')) setAsking(true); else setError(message)
    } finally { setBusy(null) }
  }
  const info = <>
    {ready ? <FolderOpen className="size-5 shrink-0 text-primary" /> : <HardDrive className="size-5 shrink-0 text-destructive" />}
    <span className="min-w-0 flex-1">
      <span className="flex items-center gap-1.5 text-ui font-medium"><span className="truncate">{workspace.name}</span><LockIcon lock={lock} /></span>
      <span className="block truncate font-mono text-[10px] text-muted-foreground" title={workspace.paths.folder}>{workspace.paths.folder}</span>
    </span>
  </>
  return <li className={cn('rounded-lg border bg-card transition-colors', ready ? 'border-border hover:border-primary/40' : 'border-destructive/40')}>
    {ready ? <div className="flex items-center">
      <button type="button" onClick={() => { if (lock === 'locked') { setError(null); setAsking(true) } else void run('open', () => openWorkspace({ data: { id: workspace.id } })) }} disabled={busy !== null} className="flex min-w-0 flex-1 items-center gap-3 py-3 pl-4 text-left">
        {info}
        {busy === 'open' ? <LoaderCircle className="size-4 animate-spin text-muted-foreground" /> : null}
      </button>
      <DropdownMenu.Root>
        <DropdownMenu.Trigger asChild>
          <button type="button" aria-label={`Menu for ${workspace.name}`} className="mx-2 rounded-md p-1.5 text-muted-foreground/70 transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"><MoreHorizontal className="size-4" /></button>
        </DropdownMenu.Trigger>
        <DropdownMenu.Portal>
          <DropdownMenu.Content align="end" sideOffset={4} className="z-50 min-w-44 rounded-md border border-border bg-popover p-1 text-ui shadow-lg">
            <DropdownMenu.Item className={itemClass} onSelect={() => setFolders(true)}><FolderInput className="size-3.5" />Folders…</DropdownMenu.Item>
            <DropdownMenu.Item className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-destructive outline-none data-highlighted:bg-destructive/10" onSelect={() => setDeleting(true)}><Trash2 className="size-3.5" />Delete…</DropdownMenu.Item>
          </DropdownMenu.Content>
        </DropdownMenu.Portal>
      </DropdownMenu.Root>
    </div> : <div className="space-y-2 px-4 py-3">
      <div className="flex items-center gap-3">{info}<CopyPathButton path={workspace.paths.folder} /></div>
      <ErrorLine variant="inline" message={workspace.problem ?? 'This workspace cannot be reached.'} />
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="outline" disabled={busy !== null} onClick={() => void run('refresh', () => refreshWorkspace({ data: { id: workspace.id } }))}>{busy === 'refresh' ? <LoaderCircle className="size-3.5 animate-spin" /> : <RefreshCw className="size-3.5" />}Refresh</Button>
        <Button size="sm" variant="outline" disabled={busy !== null} onClick={() => setFolders(true)}><FolderInput className="size-3.5" />Relocate…</Button>
        <Button size="sm" variant="ghost" disabled={busy !== null} title="Files stay where they are" onClick={() => void run('forget', () => forgetWorkspace({ data: { id: workspace.id } }))}>{busy === 'forget' ? <LoaderCircle className="size-3.5 animate-spin" /> : <X className="size-3.5" />}Remove from list</Button>
      </div>
    </div>}
    {ready && asking ? <UnlockField onCancel={() => setAsking(false)} onUnlock={async (password) => { await unlockWorkspace({ data: { id: workspace.id, password } }); await onChanged() }} /> : null}
    <ErrorLine variant="inline" message={error} className="border-t border-border px-4 py-2" />
    {folders ? <WorkspaceFoldersDialog workspace={workspace} open onOpenChange={setFolders} onChanged={onChanged} /> : null}
    <DeleteWorkspaceDialog open={deleting} onOpenChange={setDeleting} target={{ id: workspace.id, name: workspace.name, paths: workspace.paths }} onDeleted={onChanged} />
  </li>
}

/** This tab joins an already-open workspace instead of opening it again. */
function MirrorList({ locks, onMirrored }: { locks: Record<string, 'locked' | 'unlocked'>; onMirrored: () => Promise<void> }) {
  const { data } = useQuery({ queryKey: ['workspace-mirrors'], meta: { ...APP_SCOPE, reads: [resources.session] }, queryFn: () => getMirrorableWorkspaces() })
  const [busy, setBusy] = useState<string | null>(null)
  const [asking, setAsking] = useState<string | null>(null)
  if (!data?.length) return null
  return <div className="space-y-2 rounded-xl border border-border bg-card p-3">
    <p className="px-1 text-small text-muted-foreground">Already open in this app</p>
    <ul className="space-y-1.5">{data.map((workspace) => (
      <li key={workspace.storeId}>
        <button type="button" disabled={busy === workspace.storeId} className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-ui hover:bg-accent"
          onClick={() => {
            if (locks[workspace.storeId] === 'locked') { setAsking(workspace.storeId); return }
            setBusy(workspace.storeId); void mirrorWorkspace({ data: { id: workspace.storeId } }).then(onMirrored, (cause) => { if (cause instanceof Error && cause.message.includes('has a password')) setAsking(workspace.storeId) }).finally(() => setBusy(null))
          }}>
          {busy === workspace.storeId ? <LoaderCircle className="size-3.5 animate-spin text-muted-foreground" /> : <FolderOpen className="size-3.5 text-primary" />}
          <span className="truncate">{workspace.name}</span>
          <LockIcon lock={locks[workspace.storeId]} />
        </button>
        {asking === workspace.storeId ? <UnlockField onCancel={() => setAsking(null)} onUnlock={async (password) => { await unlockWorkspace({ data: { id: workspace.storeId, password } }); await onMirrored() }} /> : null}
      </li>
    ))}</ul>
  </div>
}

function WorkspacePicker({ workspaces, locks }: { workspaces: WorkspaceEntry[]; locks: Record<string, 'locked' | 'unlocked'> }) {
  const [mode, setMode] = useState<Mode>({ kind: workspaces.length ? 'list' : 'create' })
  const [adding, setAdding] = useState(false)
  const switched = useWorkspaceSwitch()
  if (mode.kind === 'create') return <CreateWorkspaceForm onDone={switched} onBack={() => setMode({ kind: 'list' })} />
  return <div className="space-y-4">
    <div className="text-center"><h1 className="text-2xl">Open a workspace</h1></div>
    <MirrorList locks={locks} onMirrored={switched} />
    {workspaces.length ? <ul className="space-y-2">{workspaces.map((workspace) => <WorkspaceRow key={workspace.id} workspace={workspace} lock={locks[workspace.id]} onChanged={switched} />)}</ul> : <p className="text-center text-ui text-muted-foreground">No workspaces yet.</p>}
    <div className="flex gap-2"><Button className="flex-1" onClick={() => setMode({ kind: 'create' })}><Plus className="size-4" />New workspace</Button><Button variant="outline" className="flex-1" onClick={() => setAdding(true)}><FolderInput className="size-4" />Add existing folder…</Button></div>
    <AddExistingDialog open={adding} onOpenChange={setAdding} onAdded={switched} />
  </div>
}

/**
 * Nothing renders until a workspace is open: storage must be usable, then a workspace opens (automatically or picked).
 * `optional` routes (app settings, workspace-optional plugins) render regardless; the gate stays mounted for them so
 * moving between routes never remounts the shell below it.
 */
export function WorkspaceGate({ optional = false, children }: { optional?: boolean; children: ReactNode }) {
  const session = useQuery(workspaceSessionQuery)
  // The shell renders only once the open workspace itself has loaded, never with a placeholder.
  const workspace = useQuery({ ...workspaceQuery, enabled: Boolean(session.data?.active) })
  const switched = useWorkspaceSwitch()
  const tried = useRef(false)
  const [opening, setOpening] = useState(false)
  const data = session.data
  useEffect(() => {
    if (tried.current || !data || data.active) return
    tried.current = true
    setOpening(true)
    void autoOpenWorkspace({ data: { preferred: rememberedTabWorkspace() } }).then(async (opened) => { if (opened) await switched() }).catch(() => {}).finally(() => setOpening(false))
  }, [data, switched])
  const activeId = data?.active?.storeId
  useEffect(() => { if (activeId) rememberTabWorkspace(activeId) }, [activeId])

  if (optional) return <>{children}</>
  if (session.isPending || opening) return <GateHold />
  if (session.isError) return <Screen><ErrorLine variant="page" className="m-0 flex-col" message={errorMessage(session.error)} onRetry={() => void session.refetch()} /></Screen>
  if (data!.active && !workspace.data) return <GateHold />
  if (!data!.active) return <Screen><WorkspacePicker key={data!.workspaces.map((item) => `${item.id}:${item.state}`).join()} workspaces={data!.workspaces} locks={data!.locks} /></Screen>
  return <>{children}</>
}

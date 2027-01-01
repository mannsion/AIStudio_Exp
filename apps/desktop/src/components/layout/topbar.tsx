import * as Dialog from '@radix-ui/react-dialog'
import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { ChevronDown, Eye, EyeOff, FolderCog, FolderOpen, Lock, Moon, PanelBottom, PanelLeft, Plus, Power, Repeat, ShieldCheck, Sun, Trash2 } from 'lucide-react'
import { type ReactNode, useState } from 'react'
import { AiQueueButton } from '~/components/ai-queue'
import { ThemeMenu } from '~/components/theme/theme-menu'
import { SettingsMenu } from '~/components/settings-menu'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { useWorkspaceSwitch } from '~/components/workspaces/workspace-gate'
import { DeleteWorkspaceDialog } from '~/components/workspaces/delete-workspace'
import { CreateWorkspaceForm } from '~/components/workspaces/create-workspace'
import { useWorkspaceNsfw } from '~/components/workspaces/nsfw-switch'
import { closeWorkspace, lockWorkspace, openWorkspace, shutdownAIStudio, workspaceSessionQuery } from '~/lib/workspaces/api'
import { useQuery } from '@tanstack/react-query'
import { workspaceQuery } from '~/lib/workspace'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { sectionForPath } from '~/sections'
import { Button } from '~/components/ui/button'
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import { useSectionDocks } from './section-docks'
import {
  setTheme,
  toggleBottom,
  toggleLeft,
  useApp,
} from '~/store/app-store'

export function Topbar() {
  const leftOpen = useApp((state) => state.left.open)
  const docks = useSectionDocks()
  const bottomOpen = useApp((state) => state.bottom.open)
  const { data: workspace } = useQuery(workspaceQuery)
  const pathname = useRouterState({ select: (state) => state.location.pathname })
  const [shutdown, setShutdown] = useState(false)

  if (shutdown) {
    return <div className="flex h-dvh w-full items-center justify-center bg-background p-6 text-foreground">
      <div className="text-center"><ShieldCheck className="mx-auto mb-3 size-8 text-primary" /><h1 className="text-xl font-sans font-semibold">AIStudio has shut down</h1><p className="mt-1 text-small text-muted-foreground">Close this window, or restart the stack from the project folder.</p></div>
    </div>
  }

  return (
    <header className='flex h-11 shrink-0 items-center gap-1 border-b border-border bg-background px-2'>
      <WorkspaceMenu name={workspace?.name ?? 'AIStudio'} onShutdown={() => setShutdown(true)} />
      <span className="hidden text-small text-muted-foreground sm:block">{sectionForPath(pathname)?.label ?? 'Workspace'}</span>
      <div className="flex-1" />
      <AiQueueButton />
      <ToolbarToggle
        label='Toggle left panel'
        active={leftOpen}
        onClick={toggleLeft}
      >
        <PanelLeft className='size-4' />
      </ToolbarToggle>

      <ToolbarToggle
        label='Toggle bottom panel'
        active={bottomOpen && docks.bottom != null}
        disabled={docks.bottom == null}
        onClick={toggleBottom}
      >
        <PanelBottom className='size-4' />
      </ToolbarToggle>
      <div className='flex items-center'><ThemeToggle /><ThemeMenu /></div>
      <div className='mx-1 h-5 w-px bg-border' />
      <SettingsMenu />

    </header>
  )
}

function ToolbarToggle({
  label,
  active,
  disabled,
  onClick,
  children,
}: {
  label: string
  active: boolean
  disabled?: boolean
  onClick: () => void
  children: ReactNode
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          variant='ghost'
          size='icon-sm'
          aria-label={label}
          aria-pressed={active}
          disabled={disabled}
          onClick={onClick}
          className={cn(active && 'bg-accent text-accent-foreground')}
        >
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  )
}

/** The open workspace's NSFW switch as a menu item: one click turns adult content on or off for the whole workspace. */
function NsfwMenuItem() {
  const nsfw = useWorkspaceNsfw()
  return <DropdownMenu.CheckboxItem checked={nsfw.on} disabled={!nsfw.ready || nsfw.saving} onCheckedChange={(checked) => void nsfw.set(checked === true)}
    title="Adult models, LoRAs and VAEs, and bare drawings of characters, in this workspace"
    className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 outline-none data-highlighted:bg-accent data-disabled:opacity-50">
    {nsfw.on ? <Eye className="size-3.5" /> : <EyeOff className="size-3.5" />}NSFW content<span className="ml-auto pl-3 text-[10px] text-muted-foreground">{nsfw.on ? 'On' : 'Off'}</span>
  </DropdownMenu.CheckboxItem>
}

/** Workspace name, switching and deleting the open workspace, and shutting AIStudio down. */
function WorkspaceMenu({ name, onShutdown }: { name: string; onShutdown: () => void }) {
  const { data } = useQuery(workspaceSessionQuery)
  const navigate = useNavigate()
  const switched = useWorkspaceSwitch()
  const active = data?.active ?? null
  const entry = active ? data?.workspaces.find((item) => item.id === active.storeId) : undefined
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [confirmShutdown, setConfirmShutdown] = useState(false)
  const [creating, setCreating] = useState(false)
  return (
    <>
      <DropdownMenu.Root>
        <DropdownMenu.Trigger asChild>
          <button type="button" className="mr-3 flex max-w-56 items-center gap-1.5 rounded px-1.5 py-1 text-small font-semibold tracking-wide hover:bg-accent" aria-label="Workspace">
            <FolderOpen className="size-3.5 shrink-0 text-primary" /><span className="truncate">{name}</span><ChevronDown className="size-3 shrink-0 text-muted-foreground" />
          </button>
        </DropdownMenu.Trigger>
        <DropdownMenu.Portal>
          <DropdownMenu.Content align="start" sideOffset={4} className="z-50 min-w-52 rounded-md border border-border bg-popover p-1 text-ui shadow-lg">
            {active ? <>
              <DropdownMenu.Item className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 outline-none data-highlighted:bg-accent" onSelect={() => void navigate({ to: '/settings/$section', params: { section: 'workspace' } })}><FolderCog className="size-3.5" />Workspace settings…</DropdownMenu.Item>
              <NsfwMenuItem />
              <DropdownMenu.Separator className="my-1 h-px bg-border" />
            </> : null}
            {active && data?.locks[active.storeId] ? <DropdownMenu.Item className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 outline-none data-highlighted:bg-accent" onSelect={() => void lockWorkspace().then(switched)}><Lock className="size-3.5" />Lock workspace</DropdownMenu.Item> : null}
            {/* every other workspace opens in one click; one with a password still locked goes through the list to ask for it */}
            {(data?.workspaces ?? []).filter((item) => item.state === 'ready' && item.id !== active?.storeId).map((item) => (
              <DropdownMenu.Item key={item.id} className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 outline-none data-highlighted:bg-accent"
                onSelect={() => void (data?.locks[item.id] === 'locked' ? closeWorkspace() : openWorkspace({ data: { id: item.id } })).then(switched)}>
                <FolderOpen className="size-3.5" /><span className="truncate">{item.name}</span>{data?.locks[item.id] === 'locked' ? <Lock className="ml-auto size-3 text-muted-foreground" /> : null}
              </DropdownMenu.Item>
            ))}
            <DropdownMenu.Item className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 outline-none data-highlighted:bg-accent" onSelect={() => setCreating(true)}><Plus className="size-3.5" />New workspace…</DropdownMenu.Item>
            <DropdownMenu.Item className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 outline-none data-highlighted:bg-accent" onSelect={() => void closeWorkspace().then(switched)}><Repeat className="size-3.5" />All workspaces…</DropdownMenu.Item>
            <DropdownMenu.Separator className="my-1 h-px bg-border" />
            {active ? <DropdownMenu.Item className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-destructive outline-none data-highlighted:bg-destructive/10" onSelect={() => setConfirmDelete(true)}><Trash2 className="size-3.5" />Delete workspace…</DropdownMenu.Item> : null}
            <DropdownMenu.Item className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-destructive outline-none data-highlighted:bg-destructive/10" onSelect={() => setConfirmShutdown(true)}><Power className="size-3.5" />Shutdown AIStudio…</DropdownMenu.Item>
          </DropdownMenu.Content>
        </DropdownMenu.Portal>
      </DropdownMenu.Root>
      {active ? <DeleteWorkspaceDialog open={confirmDelete} onOpenChange={setConfirmDelete} target={{ id: active.storeId, name: active.name, paths: entry?.paths }} onDeleted={switched} /> : null}
      {/* the picker's own form: the new workspace opens here once it is made */}
      <Dialog.Root open={creating} onOpenChange={setCreating}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-50 bg-black/50" />
          <Dialog.Content aria-describedby={undefined} onOpenAutoFocus={(event) => { event.preventDefault(); document.getElementById('create-workspace-name')?.focus() }} className="fixed top-1/2 left-1/2 z-50 max-h-[calc(100vh-3rem)] w-[min(28rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 overflow-y-auto outline-none">
            <Dialog.Title className="sr-only">New workspace</Dialog.Title>
            {creating ? <CreateWorkspaceForm onBack={() => setCreating(false)} onDone={async () => { setCreating(false); await switched() }} /> : null}
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
      <ConfirmDialog
        open={confirmShutdown}
        onOpenChange={setConfirmShutdown}
        title="Shutdown AIStudio?"
        description="Running images and agent turns everywhere are cancelled and lost, and the AIStudio stack stops. Restart it from the project folder."
        confirmLabel="Shutdown"
        destructive
        onConfirm={async () => { await shutdownAIStudio(); onShutdown() }}
      />
    </>
  )
}

/** Light or dark in one click (the system's choice reads as whichever it shows now); Settings › Appearance also offers "System". */
function ThemeToggle() {
  const theme = useApp((state) => state.theme)
  const dark = theme === 'dark' || (theme === 'system' && typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches)
  const label = dark ? 'Switch to light' : 'Switch to dark'
  return <ToolbarToggle label={label} active={false} onClick={() => setTheme(dark ? 'light' : 'dark')}>
    {dark ? <Sun className='size-4' /> : <Moon className='size-4' />}
  </ToolbarToggle>
}

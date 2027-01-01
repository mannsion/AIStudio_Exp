import { useQueryClient } from '@tanstack/react-query'
import { Plus } from 'lucide-react'
import { type FormEvent, type ReactNode, useCallback, useId, useMemo, useState } from 'react'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { FormField } from '~/components/forms/field'
import { NewFolderDialog as SharedNewFolderDialog, RenameFolderDialog as SharedRenameFolderDialog, type FolderValues } from '~/components/library/folder-dialogs'
import { ErrorLine } from '~/components/ui/alert'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Select } from '~/components/ui/select'
import { Textarea } from '~/components/ui/textarea'
import { useAction } from '~/lib/hooks/use-action'
import { plural } from '~/lib/format'
import { lineTitle } from '~/lib/image-inference/lines'
import { usePolicies } from '~/lib/policies/context'
import { usePluginHost, usePluginHostSelector, usePluginRemembered } from '~/lib/plugins/host/context'
import { createForgeFolder, createForgeSession, deleteForgeFolder, deleteForgeSession, renameForgeFolder } from '~/plugins/model-studio/client/api'
import { folderChoices, folderPath } from '~/plugins/model-studio/domain/library'
import { refreshForge, useForgeLibrary, useForgeLines, useForgeSessions } from './hooks'
import { folderHref, lineHref, sessionHref } from './tree'

function NewSessionForm({ line, folder, onDone }: { line?: string; folder?: string | null; onDone: () => void }) {
  const policies = usePolicies()
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const { lines, isPending, error: linesError } = useForgeLines()
  const library = useForgeLibrary()
  const [remembered, rememberLine] = usePluginRemembered('studio.new-session.line')
  const { busy, error, run } = useAction()
  const id = useId()
  const [chosen, setChosen] = useState(line ?? remembered)
  const [folderId, setFolderId] = useState(folder ?? '')
  const [name, setName] = useState('')
  const [concept, setConcept] = useState('')
  // A line that is not (or no longer) one of the engine's falls back to the first.
  const lineId = lines.find((item) => item.id === chosen)?.id ?? lines[0]?.id ?? ''
  const folders = useMemo(() => library.data ? folderChoices(library.data, lineId) : [], [library.data, lineId])
  const folderValue = folders.some((item) => item.id === folderId) ? folderId : ''

  function pick(next: string) {
    setChosen(next)
    setFolderId('')
    rememberLine(next)
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim() || !lineId) return
    void run(async () => {
      const session = await createForgeSession({ data: { name: name.trim(), line: lineId, folder: folderValue || null, ...(concept.trim() ? { concept: concept.trim() } : {}) } })
      refreshForge(queryClient)
      await host.navigation.open(sessionHref(session.id))
      onDone()
    })
  }

  return <ModalForm onSubmit={submit} onCancel={onDone} submitLabel="Create session" busy={busy} disabled={!name.trim() || !lineId} error={error}>
    <FormField size="sm" label="Name" htmlFor={`${id}-name`}>
      <Input id={`${id}-name`} autoFocus value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} placeholder="e.g. Neon knight" />
    </FormField>
    <FormField size="sm" label="Concept" htmlFor={`${id}-concept`}>
      <Textarea id={`${id}-concept`} rows={3} value={concept} maxLength={policies.validation.promptChars} onChange={(event) => setConcept(event.target.value)} placeholder="What to render and test LoRAs on, e.g. a knight in rain at night, neon reflections. You and the agent can change it any time." />
    </FormField>
    <FormField size="sm" label="Engine line" htmlFor={`${id}-line`}>
      {lines.length
        ? <Select id={`${id}-line`} value={lineId} disabled={busy} onChange={(event) => pick(event.target.value)}>
          {lines.map((item) => <option key={item.id} value={item.id}>{'  '.repeat(item.depth)}{item.label}</option>)}
        </Select>
        : linesError ? <ErrorLine variant="inline" message={linesError.message} />
        : isPending ? <LoadingLine what="engine lines" />
        : <EmptyState variant="inline" title="No Qwen-Image engine line is set up." />}
    </FormField>
    <FormField size="sm" label="Folder" htmlFor={`${id}-folder`}>
      <Select id={`${id}-folder`} value={folderValue} disabled={busy} onChange={(event) => setFolderId(event.target.value)}>
        <option value="">Line root</option>
        {folders.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
      </Select>
    </FormField>
  </ModalForm>
}

/** Creates a forge session: name, concept, engine line and folder. Started from a line or folder, those are preselected. Creating one opens it. */
export function NewSessionDialog({ open, onOpenChange, line, folder }: { open: boolean; onOpenChange: (open: boolean) => void; line?: string; folder?: string | null }) {
  return <Modal open={open} onOpenChange={onOpenChange} title="New forge session" description="A concept, a rack of LoRAs and everything found with them, with its own forge agent.">
    <NewSessionForm line={line} folder={folder} onDone={() => onOpenChange(false)} />
  </Modal>
}

/** A button that opens the new-session dialog (`children` replace its label; `size` xs for compact rows). */
export function NewSessionButton({ line, folder, children, size = 'sm' }: { line?: string; folder?: string | null; children?: ReactNode; size?: 'sm' | 'xs' }) {
  const [open, setOpen] = useState(false)
  return <>
    <Button size={size} onClick={() => setOpen(true)}>{children ?? <><Plus className={size === 'xs' ? 'size-3' : 'size-3.5'} />New session</>}</Button>
    {open ? <NewSessionDialog open onOpenChange={setOpen} line={line} folder={folder} /> : null}
  </>
}

/** Creates a folder in an engine line, or a subfolder (`parent`); opens the new folder's page. */
export function NewFolderDialog({ open, onOpenChange, line, parent = null }: { open: boolean; onOpenChange: (open: boolean) => void; line: string; parent?: string | null }) {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const { lines } = useForgeLines()
  const library = useForgeLibrary()
  const where = [lineTitle(lines, line), ...(library.data ? folderPath(library.data, parent).map((folder) => folder.name) : [])].join(' › ')
  const create = useCallback(async ({ name }: FolderValues) => {
    const folder = await createForgeFolder({ data: { name, line, parent } })
    refreshForge(queryClient)
    await host.navigation.open(folderHref(folder.id))
  }, [host, queryClient, line, parent])
  return <SharedNewFolderDialog open={open} onOpenChange={onOpenChange} title={parent ? 'New subfolder' : 'New folder'} intro="Folders organize sessions; they can nest."
    namePlaceholder="e.g. Lighting studies" where={where} create={create} />
}

/** Renames a folder (its place and contents stay). */
export function RenameFolderDialog({ open, onOpenChange, folderId, name }: { open: boolean; onOpenChange: (open: boolean) => void; folderId: string; name: string }) {
  const queryClient = useQueryClient()
  const folder = useMemo(() => ({ name }), [name])
  const save = useCallback(async (values: FolderValues) => {
    await renameForgeFolder({ data: { folderId, name: values.name } })
    refreshForge(queryClient)
  }, [folderId, queryClient])
  return <SharedRenameFolderDialog open={open} onOpenChange={onOpenChange} title="Rename folder" intro="Its place and contents stay." folder={folder} save={save} />
}

/** Confirms and permanently deletes a session (its renders, traces, masks and agent chat); its work stops first. */
export function DeleteSessionDialog({ sessionId, onClose }: { sessionId: string | null; onClose: () => void }) {
  const sessions = useForgeSessions()
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const session = sessions.data?.find((item) => item.id === sessionId)

  async function remove(id: string) {
    await deleteForgeSession({ data: { sessionId: id } })
    const page = sessionHref(id)
    if (pathname === page) await host.navigation.open(session ? lineHref(session.line) : '/studio')
    host.tabs.closeUnder(page)
    for (const key of [['forge-session', id], ['forge-render', id]]) queryClient.removeQueries({ queryKey: key })
    refreshForge(queryClient)
  }

  return <ConfirmDialog
    open={Boolean(sessionId)}
    onOpenChange={(open) => { if (!open) onClose() }}
    destructive
    title={`Delete ${session?.name ?? 'this session'}?`}
    description={<>
      Permanently deletes its {session ? plural(session.renders, 'render') : 'renders'}, traces, signatures, drafts and the agent chat. Work in progress is stopped. LoRAs already saved to Weightroom stay.
      <span className="mt-2 block font-medium text-foreground">There is no trash. This can&apos;t be undone.</span>
    </>}
    confirmLabel="Delete forever"
    onConfirm={() => sessionId ? remove(sessionId) : undefined}
  />
}

/** Confirms deleting a folder. Only the folder goes: its sessions and subfolders move to its parent folder, or to its line's root. */
export function DeleteFolderDialog({ folderId, onClose }: { folderId: string | null; onClose: () => void }) {
  const library = useForgeLibrary()
  const sessions = useForgeSessions()
  const { lines } = useForgeLines()
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const folders = library.data?.folders ?? []
  const folder = folders.find((item) => item.id === folderId)
  const parent = folder?.parent ? folders.find((item) => item.id === folder.parent) : undefined
  const held = folder ? (sessions.data ?? []).filter((session) => session.folder === folder.id).length : 0
  const inside = folder ? folders.filter((item) => item.parent === folder.id).length : 0
  const destination = parent ? `"${parent.name}"` : `the root of ${lineTitle(lines, folder?.line ?? '')}`
  const parentHref = parent ? folderHref(parent.id) : folder ? lineHref(folder.line) : '/studio'

  async function remove(id: string) {
    const page = folderHref(id)
    await deleteForgeFolder({ data: { folderId: id } })
    refreshForge(queryClient)
    if (pathname === page) await host.navigation.open(parentHref)
    host.tabs.closeUnder(page)
  }

  return <ConfirmDialog
    open={Boolean(folderId)}
    onOpenChange={(open) => { if (!open) onClose() }}
    destructive
    title={`Delete ${folder?.name ?? 'this folder'}?`}
    description={folder
      ? <>It holds {plural(held, 'session')} and {plural(inside, 'subfolder')}. They move to {destination}. Nothing else is deleted.</>
      : 'This folder no longer exists.'}
    confirmLabel="Delete folder"
    onConfirm={() => folderId ? remove(folderId) : undefined}
  />
}

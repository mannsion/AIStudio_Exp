import { useQueryClient } from '@tanstack/react-query'
import { Trash2 } from 'lucide-react'
import { type FormEvent, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { useAction } from '~/lib/hooks/use-action'
import type { WorkspacePaths } from '~/lib/storage/types'
import { deleteWorkspace } from '~/lib/workspaces/api'

/** The workspace to delete: one listed or open here, with its folders when known. */
export type DeleteTarget = { id: string; name: string; paths?: WorkspacePaths }

/** Names compare spaces collapsed, case ignored. */
const normalized = (name: string) => name.trim().replace(/\s+/g, ' ').toLowerCase()

/**
 * Deletes a workspace and its folders for good. The name must be typed. Running work in it stops and every tab on it
 * returns to the workspace list.
 */
export function DeleteWorkspaceDialog({ open, onOpenChange, target, onDeleted }: {
  open: boolean
  onOpenChange: (open: boolean) => void
  target: DeleteTarget
  onDeleted: () => Promise<void>
}) {
  const queryClient = useQueryClient()
  const [name, setName] = useState('')
  const { run, busy, error, clear } = useAction()
  const ready = normalized(name) === normalized(target.name)
  const folders = target.paths ? [target.paths.folder, target.paths.images, target.paths.videos].filter((path): path is string => Boolean(path)) : []
  function close() {
    setName('')
    clear()
    onOpenChange(false)
  }
  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!ready || busy) return
    const done = await run(async () => { await deleteWorkspace({ data: { id: target.id, name } }); return true })
    if (!done) return
    close()
    await queryClient.invalidateQueries({ queryKey: ['workspace-mirrors'] })
    await onDeleted()
  }
  return <Modal open={open} onOpenChange={(next) => { if (!busy && !next) close() }} width="md" icon={Trash2}
    title={`Delete "${target.name}"?`}
    description="Everything in it is deleted for good: sessions, images, boards, its settings and agent conversations. Nothing can bring it back. Running images and agent turns in it stop, and every tab on it returns to the workspace list."
  >
    <ModalForm onSubmit={(event) => void submit(event)} onCancel={close} submitLabel="Delete forever" tone="destructive" busy={busy} disabled={!ready} error={error}>
      {folders.length ? <div className="text-small text-muted-foreground">
        <p>These folders are removed:</p>
        <ul className="mt-1 space-y-0.5">{folders.map((path) => <li key={path} className="truncate font-mono text-[11px] text-foreground" title={path}>{path}</li>)}</ul>
      </div> : null}
      <FormField size="sm" label={`Type ${target.name} to confirm`} htmlFor="delete-workspace-name">
        <Input id="delete-workspace-name" autoFocus autoComplete="off" aria-label="Workspace name" value={name} onChange={(event) => setName(event.target.value)} />
      </FormField>
    </ModalForm>
  </Modal>
}

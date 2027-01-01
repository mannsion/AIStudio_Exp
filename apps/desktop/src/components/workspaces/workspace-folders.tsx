import { FolderInput } from 'lucide-react'
import { type FormEvent, useState } from 'react'
import { CopyPathButton, PathInput } from '~/components/storage/path-field'
import { FormField } from '~/components/forms/field'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { useAction } from '~/lib/hooks/use-action'
import type { WorkspaceEntry } from '~/lib/storage/types'
import { addExistingWorkspace, relocateWorkspace, renameWorkspace } from '~/lib/workspaces/api'

const NAME_CHARS = 64

/**
 * A workspace's name and folders. Changing a folder only points the workspace at it: files are not moved. A workspace
 * whose drive is missing can only be relocated (its name stays).
 */
export function WorkspaceFoldersDialog({ workspace, open, onOpenChange, onChanged }: {
  workspace: WorkspaceEntry
  open: boolean
  onOpenChange: (open: boolean) => void
  onChanged: () => Promise<void>
}) {
  const ready = workspace.state === 'ready'
  const [name, setName] = useState(workspace.name)
  const [folder, setFolder] = useState(workspace.paths.folder)
  const [images, setImages] = useState(workspace.paths.images ?? '')
  const [videos, setVideos] = useState(workspace.paths.videos ?? '')
  const { run, busy, error } = useAction()
  const pathsChanged = folder.trim() !== workspace.paths.folder || (images.trim() || null) !== workspace.paths.images || (videos.trim() || null) !== workspace.paths.videos
  const nameChanged = ready && name.trim() !== workspace.name
  async function save(event: FormEvent) {
    event.preventDefault()
    await run(async () => {
      if (nameChanged) await renameWorkspace({ data: { id: workspace.id, name: name.trim() } })
      if (pathsChanged) await relocateWorkspace({ data: { id: workspace.id, paths: { folder: folder.trim(), images: images.trim() || null, videos: videos.trim() || null } } })
      await onChanged()
      onOpenChange(false)
    })
  }
  return <Modal open={open} onOpenChange={(next) => { if (!busy) onOpenChange(next) }} icon={FolderInput} width="md" title={ready ? `Folders of "${workspace.name}"` : `Relocate "${workspace.name}"`}
    description={ready ? 'Rename the workspace or point it at other folders. Files are not moved: move them yourself first.' : 'Point the workspace at the folders its files are in now. Files are not moved.'}>
    <ModalForm onSubmit={(event) => void save(event)} onCancel={() => onOpenChange(false)} submitLabel={ready ? 'Save' : 'Relocate'} busy={busy} error={error}
      disabled={!folder.trim() || (!nameChanged && !pathsChanged) || (ready && !name.trim())}>
      {ready ? <FormField size="sm" label="Name" htmlFor="workspace-folders-name"><Input id="workspace-folders-name" value={name} onChange={(event) => setName(event.target.value)} maxLength={NAME_CHARS} /></FormField> : null}
      {([['Workspace folder', folder, setFolder, 'Absolute path'], ['Images folder', images, setImages, 'Inside the workspace folder'], ['Videos folder', videos, setVideos, 'Inside the workspace folder']] as const).map(([label, value, set, placeholder]) =>
        <FormField key={label} size="sm" label={label}>
          <div className="flex items-center gap-1"><PathInput label={label} value={value} onChange={set} placeholder={placeholder} />{value ? <CopyPathButton path={value} label={`Copy ${label.toLowerCase()} path`} /> : null}</div>
        </FormField>)}
    </ModalForm>
  </Modal>
}

/** Adds a folder that already holds a workspace (made elsewhere, on another machine or after a Forget). */
export function AddExistingDialog({ open, onOpenChange, onAdded }: { open: boolean; onOpenChange: (open: boolean) => void; onAdded: () => Promise<void> }) {
  const [folder, setFolder] = useState('')
  const { run, busy, error } = useAction()
  async function add(event: FormEvent) {
    event.preventDefault()
    await run(async () => {
      await addExistingWorkspace({ data: { folder: folder.trim() } })
      setFolder('')
      await onAdded()
      onOpenChange(false)
    })
  }
  return <Modal open={open} onOpenChange={(next) => { if (!busy) onOpenChange(next) }} icon={FolderInput} title="Add existing folder" description="Type the absolute path of a workspace folder (the one that holds aistudio.workspace.json).">
    <ModalForm onSubmit={(event) => void add(event)} onCancel={() => onOpenChange(false)} submitLabel="Add" busy={busy} error={error} disabled={!folder.trim()}>
      <PathInput label="Workspace folder" value={folder} onChange={setFolder} placeholder="/path/to/workspace" />
    </ModalForm>
  </Modal>
}

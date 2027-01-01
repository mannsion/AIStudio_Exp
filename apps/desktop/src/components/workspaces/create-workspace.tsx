import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, ChevronRight, LoaderCircle, Plus } from 'lucide-react'
import { type FormEvent, useEffect, useState } from 'react'
import { PathInput, useRememberedFlag } from '~/components/storage/path-field'
import { Button } from '~/components/ui/button'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '~/components/ui/collapsible'
import { Input } from '~/components/ui/input'
import { cn } from '~/lib/utils'
import { storagePathsQuery } from '~/lib/storage/api'
import type { CreateWorkspaceInput, WorkspacePathsPreview } from '~/lib/storage/types'
import { createWorkspace, previewWorkspacePaths } from '~/lib/workspaces/api'
import { WorkspacePluginChoices } from './plugin-choices'
import { ErrorLine } from '~/components/ui/alert'
import { errorMessage } from '~/lib/format'
import { FormField } from '~/components/forms/field'

const NAME_CHARS = 64

/** The three folder choices of a new workspace; an empty field takes the default (Settings › Storage). */
export function CreateWorkspaceForm({ onDone, onBack }: { onDone: () => Promise<void>; onBack: () => void }) {
  const defaults = useQuery(storagePathsQuery)
  const [name, setName] = useState('')
  const [folder, setFolder] = useState('')
  const [images, setImages] = useState('')
  const [videos, setVideos] = useState('')
  const [disabledPlugins, setDisabledPlugins] = useState<string[]>([])
  const [foldersOpen, setFoldersOpen] = useRememberedFlag('aistudio.create-workspace.folders', false)
  const [preview, setPreview] = useState<WorkspacePathsPreview | null>(null)
  const [previewError, setPreviewError] = useState<string | null>(null)
  const [previewing, setPreviewing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const input = (): CreateWorkspaceInput => ({
    name: name.trim(),
    paths: { ...(folder.trim() ? { folder: folder.trim() } : {}), ...(images.trim() ? { images: images.trim() } : {}), ...(videos.trim() ? { videos: videos.trim() } : {}) },
    disabledPlugins,
  })

  // Debounced: the server resolves the paths and checks them (writable, not inside another workspace) as fields change.
  useEffect(() => {
    if (!name.trim()) { setPreview(null); setPreviewError(null); setPreviewing(false); return }
    let current = true
    setPreviewing(true)
    const timer = setTimeout(() => {
      previewWorkspacePaths({ data: input() })
        .then((result) => { if (current) { setPreview(result); setPreviewError(null) } })
        .catch((cause) => { if (current) { setPreview(null); setPreviewError(errorMessage(cause)) } })
        .finally(() => { if (current) setPreviewing(false) })
    }, 350)
    return () => { current = false; clearTimeout(timer) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [name, folder, images, videos])

  const problems = preview?.problems ?? []
  const blocked = !name.trim() || previewing || problems.length > 0 || Boolean(previewError)

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (blocked) return
    setBusy(true); setError(null)
    try {
      await createWorkspace({ data: input() })
      await onDone()
    } catch (cause) { setError(errorMessage(cause)) } finally { setBusy(false) }
  }

  const base = defaults.data?.workspaces
  return <form onSubmit={(event) => void submit(event)} className="space-y-4 rounded-xl border border-border bg-card p-5">
    <div className="flex items-center gap-2"><Button type="button" size="icon-sm" variant="ghost" aria-label="Back" onClick={onBack}><ArrowLeft className="size-4" /></Button><h1 className="font-sans text-ui font-semibold">New workspace</h1></div>
    <FormField size="sm" label="Name" htmlFor="create-workspace-name"><Input id="create-workspace-name" autoFocus value={name} onChange={(event) => setName(event.target.value)} maxLength={NAME_CHARS} placeholder="My studio" /></FormField>
    <Collapsible open={foldersOpen} onOpenChange={setFoldersOpen}>
      <CollapsibleTrigger className="flex w-full items-center gap-1.5 text-small text-muted-foreground hover:text-foreground">
        <ChevronRight className={cn('size-3.5 transition-transform', foldersOpen && 'rotate-90')} />Folders
        <span className="ml-auto truncate pl-3 font-mono text-[11px]" title={preview?.paths.folder}>{preview?.paths.folder ?? ''}</span>
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-2 space-y-3">
        <FormField size="sm" label="Workspace folder"><PathInput label="Workspace folder" value={folder} onChange={setFolder} placeholder={base ? `${base}/<name>` : 'Default workspaces folder'} /></FormField>
        <FormField size="sm" label="Images folder"><PathInput label="Images folder" value={images} onChange={setImages} placeholder={defaults.data?.images ?? 'Inside the workspace folder'} /></FormField>
        <FormField size="sm" label="Videos folder"><PathInput label="Videos folder" value={videos} onChange={setVideos} placeholder={defaults.data?.videos ?? 'Inside the workspace folder'} /></FormField>
        <p className="text-[11px] leading-relaxed text-muted-foreground">Absolute paths. Leave a field empty for its default. Folders that do not exist yet are created.</p>
      </CollapsibleContent>
    </Collapsible>
    {preview ? <div className="space-y-0.5 rounded-md bg-muted/50 p-2.5 text-[11px] text-muted-foreground">
      <p className="truncate" title={preview.paths.folder}>Workspace: <span className="font-mono text-foreground">{preview.paths.folder}</span></p>
      <p className="truncate" title={preview.paths.images ?? undefined}>Images: <span className="font-mono text-foreground">{preview.paths.images ?? 'inside the workspace'}</span></p>
      <p className="truncate" title={preview.paths.videos ?? undefined}>Videos: <span className="font-mono text-foreground">{preview.paths.videos ?? 'inside the workspace'}</span></p>
    </div> : null}
    {problems.map((problem) => <ErrorLine key={problem} variant="inline" message={problem} />)}
    <ErrorLine variant="inline" message={previewError} />
    <WorkspacePluginChoices disabled={disabledPlugins} onChange={setDisabledPlugins} />
    <ErrorLine variant="inline" message={error} />
    <Button type="submit" className="w-full" disabled={busy || blocked}>{busy || previewing ? <LoaderCircle className="size-4 animate-spin" /> : <Plus className="size-4" />}Create and open</Button>
  </form>
}

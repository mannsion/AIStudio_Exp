import { PluginLink, usePluginHost, usePluginRemembered, usePluginRememberedJson } from '~/lib/plugins/host/context'
import { scratchPictureRef } from '~/plugins/image-edit/make/contracts/picture'
import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import {
  Braces, Clapperboard, ClipboardCopy, Dices, Folder, Hash, ImageUp, Images, Layers, Pencil, Maximize2, MoreHorizontal, RotateCcw, Search, Star, Trash2, WandSparkles, X,
} from 'lucide-react'
import { useQuery } from '@tanstack/react-query'
import { type RefObject, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { PictureDropZone } from '~/components/pictures/drag'
import type { DraggedPicture } from '~/lib/pictures/types'
import { AddFromImports } from '~/plugins/image-edit/make/client/gallery/add-from-imports'
import { detailSessionsQuery, sendPicturesToDetail } from '~/plugins/image-edit/client/detail-api'
import { detailPage } from '~/plugins/image-edit/contracts/paths'
import { useEngines } from '~/lib/catalog/context'
import { effectiveSessionSizeQuery, scopeViewQuery, sessionEnginesQuery } from '~/plugins/image-edit/make/client/api'
import { RunProgress } from '~/components/image-runs/run-progress'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { Input } from '~/components/ui/input'
import { cn } from '~/lib/utils'
import { folderPath } from '~/plugins/image-edit/make/domain/scopes'
import { useImageLibrary } from '~/plugins/image-edit/make/client/library/hooks'
import { scopeHref } from '~/plugins/image-edit/make/client/library/tree'
import { useImageSession, useImageSessionJob } from '~/plugins/image-edit/make/client/state/session-context'
import { DeleteSessionDialog } from '~/plugins/image-edit/make/client/workspace/delete-session'
import { openImageMetadata, openImageViewer } from '~/plugins/image-edit/make/client/viewer/image-windows'
import { gallerySelection, useGallerySelection } from '~/plugins/image-edit/make/client/viewer/viewer-store'
import { withTabSession } from '~/lib/session/tab-session'
import { imageDetailCapability } from '~/lib/plugins/capabilities/image-detail'
import { videoH3TestCapability } from '~/lib/plugins/capabilities/video-h3test'
import { type GalleryHandle, type GalleryImage, imageRef, ScratchImageGrid } from '~/plugins/image-edit/make/client/gallery/image-grid'
import { dismissDeleteProblem, useDeleteImages, useDeleteProblem } from '~/plugins/image-edit/make/client/gallery/delete-images'
import type { ContextMenuItem } from '~/components/ui/context-menu'
import { usePolicies } from '~/lib/policies/context'

/** A tile's button over its image: legible on any picture. */
const TILE_BUTTON = 'size-6 bg-background/85 shadow-sm backdrop-blur hover:bg-background'

const menuItem = 'flex cursor-default items-center gap-2 rounded px-2 py-1.5 outline-none data-highlighted:bg-accent data-disabled:opacity-50'

function copy(text: string) {
  void navigator.clipboard.writeText(text)
}

/** A session's own pictures: dropping one back onto its gallery does nothing. */
const OWN_SOURCES = ['scratch-image']

/** The center of /images/$sessionId: the session's gallery with its live run. */
/** The running image's progress: the only part of the gallery that follows each step. */
function LiveRunProgress({ sessionId, onCancel, cancelling }: { sessionId: string; onCancel: () => Promise<unknown>; cancelling: boolean }) {
  const job = useImageSessionJob(sessionId)
  return job?.running ? <RunProgress job={job} tile onCancel={() => void onCancel()} cancelling={cancelling} /> : null
}

/** The toolbar's Delete while images are selected: deletes them at once, as Delete does in the gallery. */
function DeleteSelected({ sessionId, grid }: { sessionId: string; grid: RefObject<GalleryHandle | null> }) {
  const count = useGallerySelection(sessionId).ids.size
  if (!count) return null
  return <Button size="sm" variant="outline" title="Delete the selected images (Del)" onClick={() => grid.current?.deleteSelected()}
    className="text-destructive hover:bg-destructive/10 hover:text-destructive">
    <Trash2 className="size-3.5" />Delete {count}
  </Button>
}

/** Why a deletion brought images back (refused or failed): until the next deletion or Dismiss. */
function DeleteProblem({ sessionId }: { sessionId: string }) {
  const problem = useDeleteProblem(sessionId)
  if (!problem) return null
  return <ErrorLine variant="banner" message={problem} onClear={() => dismissDeleteProblem(sessionId)} className="m-2 shrink-0" />
}

const NO_PLACES: Record<string, string> = {}
const NO_ENGINE_FILTERS: Record<string, string[]> = {}
const isStringListMap = (value: unknown): value is Record<string, string[]> => Boolean(value) && typeof value === 'object' && !Array.isArray(value) && Object.values(value as object).every((item) => Array.isArray(item) && item.every((id) => typeof id === 'string'))
const isStringMap = (value: unknown): value is Record<string, string> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)

export function SessionGallery() {
  const host = usePluginHost()
  const policies = usePolicies()
  const sizes = policies.ui.gallery.sizes
  const workspace = useImageSession()
  const { session } = workspace
  const [name, setName] = useState('')
  // remembered: the thumbnail size for every gallery, and each session's own filter (the newest sessions' only)
  const [size, setSize] = usePluginRemembered('images.gallery.size', policies.ui.gallery.defaultSize)
  const [queries, setSearches] = usePluginRememberedJson('images.gallery.search', NO_PLACES, isStringMap)
  const query = queries[workspace.sessionId] ?? ''
  const setQuery = (value: string) => {
    const next = Object.fromEntries(Object.entries(queries).filter(([id]) => id !== workspace.sessionId))
    if (value) next[workspace.sessionId] = value
    setSearches(Object.fromEntries(Object.entries(next).slice(-50)))
  }
  const [confirmSession, setConfirmSession] = useState(false)
  useEffect(() => { setName(session?.name ?? '') }, [session?.id, session?.name])
  const [concept, setConceptText] = useState('')
  useEffect(() => { setConceptText(session?.concept ?? '') }, [session?.id, session?.concept])
  const registry = useEngines()
  const [editProblem, setEditProblem] = useState<string | null>(null)
  const [picked, setPickedEngines] = usePluginRememberedJson('images.gallery.engines', NO_ENGINE_FILTERS, isStringListMap)
  const engineFilter = useMemo(() => picked[workspace.sessionId] ?? [], [picked, workspace.sessionId])
  const setEngineFilter = (value: string[]) => {
    const next = Object.fromEntries(Object.entries(picked).filter(([id]) => id !== workspace.sessionId))
    if (value.length) next[workspace.sessionId] = value
    setPickedEngines(Object.fromEntries(Object.entries(next).slice(-50)))
  }
  const sessionEngines = useQuery({ ...sessionEnginesQuery(workspace.sessionId), enabled: Boolean(workspace.sessionId) })
  const scopeView = useQuery({ ...scopeViewQuery({ kind: 'session', id: workspace.sessionId }), enabled: Boolean(workspace.sessionId) })
  const detailSessions = useQuery(detailSessionsQuery)
  const library = useImageLibrary()
  // deleting: at once, no question (delete-images.ts); the toolbar's Delete asks the grid, which moves the cursor on
  const deleteImages = useDeleteImages(workspace.sessionId)
  const grid = useRef<GalleryHandle | null>(null)
  // handlers keep their identity: the drop zone and the picker never redraw the gallery for a new function
  const addRef = useRef(workspace.addPictures)
  addRef.current = workspace.addPictures
  const addPictures = useCallback((items: DraggedPicture[]) => { void addRef.current(items) }, [])
  // The size and steps the next generation would use (resolved the same way session-jobs.ts `plan` does), for the
  // header. Above the early returns: a hook after them would change the hook order once the session loads (React
  // throws, the plugin crashes).
  const effectiveSize = useQuery({ ...effectiveSessionSizeQuery(workspace.sessionId), enabled: Boolean(workspace.sessionId) })

  if (workspace.sessionError) {
    return <ErrorLine variant="page" message={errorMessage(workspace.sessionError)} onRetry={workspace.refetchSession} />
  }
  if (!session) return workspace.sessionPending ? <LoadingLine what="session" className="p-8" /> : <EmptyState variant="inline" title="This session no longer exists." className="m-8" />

  const locked = workspace.running || workspace.agentRunning
  // the engine this session generates on now, and the folders it sits in, outermost first
  const currentEngine = (scopeView.data as { setup?: { engine?: string } } | undefined)?.setup?.engine ?? null
  const engineLabel = (id: string) => registry.image.find((engine) => engine.id === id)?.label ?? id
  const engineShort = (id: string) => registry.image.find((engine) => engine.id === id)?.short ?? id
  const path = library.data ? folderPath(library.data, session.folder ?? null) : []
  // How the last run ended (saved with the session; a finished image clears it), hidden while new work runs.
  const lastEnded = session.lastRunEnded ?? null
  const edge = (sizes.find((item) => item.label === size) ?? sizes.find((item) => item.label === policies.ui.gallery.defaultSize)!).edge

  /** A tile's right-click menu (an uploaded image has no recipe, prompt or seed, to repeat or copy); the grid adds Delete. */
  const menu = (image: GalleryImage): ContextMenuItem[] => {
    const recipe = image.operation !== 'upload'
    const detail = host.capabilities.get(imageDetailCapability)
    // as in a file manager: the selection when the image is in it, else the image alone
    // a plugin loaded before it declared this capability throws on asking: the menu then simply has no H3Test entry
    const h3test = (() => { try { return host.capabilities.get(videoH3TestCapability) } catch { return undefined } })()
    const sendToH3Test = () => {
      const ids = gallerySelection(session.id).ids
      const picked = ids.has(image.id) && ids.size > 1 ? [...ids] : [image.id]
      h3test?.open(picked.map((id) => ({ ref: scratchPictureRef(image.sessionId, id), label: id === image.id ? image.label : `Image ${id.slice(0, 8)}`, thumbnailUrl: withTabSession(`/api/images/${image.sessionId}/${id}?thumb=96`) })))
    }
    const sendToDetail = () => {
      const ids = gallerySelection(session.id).ids
      const picked = ids.has(image.id) && ids.size > 1 ? [...ids] : [image.id]
      detail?.open(picked.map((id) => ({ kind: 'picture' as const, ref: scratchPictureRef(image.sessionId, id), label: id === image.id ? image.label : `Image ${id.slice(0, 8)}`, thumbnailUrl: withTabSession(`/api/images/${image.sessionId}/${id}?thumb=96`) })))
    }
    const pickedPictures = () => {
      const ids = gallerySelection(session.id).ids
      const list = ids.has(image.id) && ids.size > 1 ? [...ids] : [image.id]
      return list.map((id) => ({ kind: 'picture' as const, ref: scratchPictureRef(image.sessionId, id), label: id === image.id ? image.label : `Image ${id.slice(0, 8)}` }))
    }
    const editIn = (target: { new: string } | { id: string }) => {
      setEditProblem(null)
      sendPicturesToDetail({ data: { pictures: pickedPictures(), target: { session: target, firstAs: 'main' } } })
        .then(({ sessionId }) => host.navigation.open(detailPage(sessionId)))
        .catch((error: unknown) => setEditProblem(errorMessage(error)))
    }
    const detailTargets = [...(detailSessions.data ?? [])].sort((a, b) => b.updatedAt - a.updatedAt).slice(0, 12)
    return [
      { label: 'Make current', icon: Star, disabled: image.id === session.currentImageId || workspace.busy, onSelect: () => void workspace.select(image.id) },
      ...(recipe ? [
        { label: 'New variation (new seed)', icon: Dices, disabled: locked || workspace.busy, onSelect: () => void workspace.rerun(image.id, 'variation') },
        { label: 'Replay exactly', icon: RotateCcw, disabled: locked || workspace.busy, onSelect: () => void workspace.rerun(image.id, 'replay') },
      ] : []),
      { label: 'Edit in session', icon: Pencil, children: [
        { label: 'New edit session', onSelect: () => editIn({ new: image.label }) },
        ...(detailTargets.length ? [null, ...detailTargets.map((target) => ({ label: target.name, onSelect: () => editIn({ id: target.id }) }))] : []),
      ] },
      ...(detail ? [{ label: 'Send to Detail…', icon: ImageUp, onSelect: sendToDetail }] : []),
      ...(h3test ? [{ label: 'Send to H3Test…', icon: Clapperboard, onSelect: sendToH3Test }] : []),
      null,
      ...(recipe ? [{ label: 'Copy prompt', icon: ClipboardCopy, onSelect: () => copy(image.prompt) }] : []),
      { label: 'Copy image id', icon: Hash, onSelect: () => copy(image.id) },
    ]
  }

  /** A tile's buttons, over the top right of its image while it is open (the grid adds its ✕ after them). */
  const actions = (image: GalleryImage) => <>
    <Button size="icon-sm" variant="secondary" className={TILE_BUTTON} aria-label="View larger" title="View larger (double-click, Enter)" onClick={() => openImageViewer(imageRef(image), policies, host)}><Maximize2 className="size-3" /></Button>
    <Button size="icon-sm" variant="secondary" className={TILE_BUTTON} aria-label="Show metadata" title="metadata.json" onClick={() => openImageMetadata(imageRef(image), policies, host)}><Braces className="size-3" /></Button>
    <Button size="icon-sm" variant="secondary" className={TILE_BUTTON} aria-label="Edit with the agent" title="Edit with the agent" disabled={locked || workspace.busy} onClick={() => void workspace.editWithAgent(image.id)}><WandSparkles className="size-3" /></Button>
  </>

  return <div className="flex h-full min-h-0 flex-col">
    <header className="flex shrink-0 flex-wrap items-center gap-2 border-b border-border px-4 py-2">
      <Input aria-label="Session name" value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)}
        onBlur={() => { if (name.trim() && name !== session.name) void workspace.rename(name); else setName(session.name) }}
        onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); if (event.key === 'Escape') { setName(session.name); event.currentTarget.blur() } }}
        className="h-8 w-64 border-transparent bg-transparent px-1.5 font-serif text-heading font-semibold shadow-none hover:border-input focus-visible:border-input" />
      {currentEngine ? <span title="The engine this session generates on now" className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-border px-2 py-0.5 text-small text-muted-foreground">
        <Layers className="size-3.5" />{engineLabel(currentEngine)}
      </span> : null}
      {path.length ? <nav aria-label="Folder" className="flex min-w-0 items-center gap-1.5 text-small text-muted-foreground">
        <Folder className="size-3.5 shrink-0" />
        {path.map((item, index) => <span key={item.id} className="flex min-w-0 items-center gap-1.5">
          {index ? <span aria-hidden>›</span> : null}
          <PluginLink href={scopeHref({ kind: 'folder', id: item.id })} className="truncate hover:text-foreground hover:underline">{item.name}</PluginLink>
        </span>)}
      </nav> : null}
      {effectiveSize.data?.problem
        ? <span className="text-small text-amber-700 dark:text-amber-300">{effectiveSize.data.problem}</span>
        : <span className="text-small text-muted-foreground">
          {effectiveSize.data?.size ? `${effectiveSize.data.size.width}×${effectiveSize.data.size.height}${effectiveSize.data.output ? ` → ${effectiveSize.data.output.width}×${effectiveSize.data.output.height}` : ''} · ${effectiveSize.data.size.source}` : effectiveSize.isPending ? 'size…' : 'no size known'} · {effectiveSize.data?.steps != null ? `${effectiveSize.data.steps} steps` : effectiveSize.isPending ? 'steps…' : 'no steps known'}
        </span>}
      <div className="flex-1" />
      {/* after the spacer: showing up, it takes the spacer's room and nothing at the right moves */}
      <DeleteSelected sessionId={session.id} grid={grid} />
      <AddFromImports onPick={addPictures} disabled={workspace.busy} title="Add pictures to this session" />
      <div className="relative"><Search className="pointer-events-none absolute top-2 left-2 size-3.5 text-muted-foreground" /><Input aria-label="Filter images" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Filter by label, tag, prompt, id" className="h-7 w-60 pl-7 pr-6 text-small" />{query ? <button type="button" onClick={() => setQuery('')} aria-label="Clear filter" className="absolute top-2 right-2"><X className="size-3" /></button> : null}</div>
      <DropdownMenu.Root>
        <DropdownMenu.Trigger asChild><Button size="sm" variant="outline" aria-label="Filter by engine" title="Show only images made on some engines"><Layers className="size-3.5" />Engines{engineFilter.length ? <span className="rounded-full bg-primary px-1.5 text-[10px] font-medium text-primary-foreground">{engineFilter.length}</span> : null}</Button></DropdownMenu.Trigger>
        <DropdownMenu.Portal>
          <DropdownMenu.Content align="end" sideOffset={4} className="z-50 min-w-48 rounded-md border border-border bg-popover p-1 text-ui shadow-lg">
            {sessionEngines.data?.map((item) => <DropdownMenu.CheckboxItem key={item.engine} className={menuItem} checked={engineFilter.includes(item.engine)} onSelect={(event) => event.preventDefault()}
              onCheckedChange={(on) => setEngineFilter(on ? [...engineFilter, item.engine] : engineFilter.filter((id) => id !== item.engine))}>
              <span className="w-3.5 text-center"><DropdownMenu.ItemIndicator>✓</DropdownMenu.ItemIndicator></span>{engineShort(item.engine)} · {item.count}
            </DropdownMenu.CheckboxItem>)}
            {sessionEngines.data?.length ? <DropdownMenu.Separator className="my-1 h-px bg-border" /> : null}
            <DropdownMenu.Item className={menuItem} disabled={!currentEngine} onSelect={() => { if (currentEngine) setEngineFilter([currentEngine]) }}>Current engine</DropdownMenu.Item>
            <DropdownMenu.Item className={menuItem} disabled={!engineFilter.length} onSelect={() => setEngineFilter([])}>All engines</DropdownMenu.Item>
          </DropdownMenu.Content>
        </DropdownMenu.Portal>
      </DropdownMenu.Root>
      <div role="group" aria-label="Thumbnail size" className="flex rounded-md border border-border p-0.5">
        {sizes.map((item) => <button key={item.label} type="button" aria-pressed={size === item.label} onClick={() => setSize(item.label)} className={cn('rounded px-1.5 text-[10px] font-medium', size === item.label ? 'bg-accent text-foreground' : 'text-muted-foreground hover:text-foreground')}>{item.label}</button>)}
      </div>
      <DropdownMenu.Root>
        <DropdownMenu.Trigger asChild><Button size="icon-sm" variant="ghost" aria-label="Session actions"><MoreHorizontal className="size-4" /></Button></DropdownMenu.Trigger>
        <DropdownMenu.Portal>
          <DropdownMenu.Content align="end" sideOffset={4} className="z-50 min-w-44 rounded-md border border-border bg-popover p-1 text-ui shadow-lg">
            <DropdownMenu.Item className={menuItem} onSelect={() => copy(session.id)}><Hash className="size-3.5" />Copy session id</DropdownMenu.Item>
            <DropdownMenu.Item className={cn(menuItem, 'text-destructive data-highlighted:bg-destructive/10')} onSelect={() => setConfirmSession(true)}><Trash2 className="size-3.5" />Delete session…</DropdownMenu.Item>
          </DropdownMenu.Content>
        </DropdownMenu.Portal>
      </DropdownMenu.Root>
      {/* the second row: what the session started with (a starting point; each request decides), saved on blur or Enter */}
      <Input aria-label="Starts with" value={concept} maxLength={policies.validation.descriptionChars} placeholder="What this session starts with (optional; each request decides what it makes)"
        onChange={(event) => setConceptText(event.target.value)}
        onBlur={() => { void workspace.setConcept(concept) }}
        onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); if (event.key === 'Escape') { setConceptText(session.concept ?? ''); event.currentTarget.blur() } }}
        className="h-7 w-full basis-full border-transparent bg-transparent px-1.5 text-small text-muted-foreground shadow-none hover:border-input focus-visible:border-input focus-visible:text-foreground" />
    </header>

    {editProblem ? <ErrorLine variant="banner" message={editProblem} onClear={() => setEditProblem(null)} className="m-2 shrink-0" /> : null}
    {workspace.actionError || (lastEnded && !locked)
      ? <ErrorLine variant="banner" className="m-2 shrink-0" onClear={workspace.actionError ? workspace.clearActionError : undefined}
          message={workspace.actionError ?? (lastEnded ? `The last image ${lastEnded.status === 'cancelled' ? 'was cancelled' : 'failed'}${lastEnded.error ? `: ${lastEnded.error}` : '.'}` : '')} />
      : null}
    <DeleteProblem sessionId={session.id} />

    <PictureDropZone onDrop={addPictures} own={{ sources: OWN_SOURCES, container: session.id }} label="Drop pictures to add them to this session" className="flex min-h-0 flex-1 flex-col">
    <ScratchImageGrid
      key={session.id}
      ref={grid}
      className="flex-1"
      sessionId={session.id}
      query={query.trim()}
      engines={engineFilter}
      edge={edge}
      currentId={session.currentImageId}
      actions={actions}
      actionsVersion={`${locked}:${workspace.busy}`}
      menu={menu}
      onOpen={(image) => openImageViewer(imageRef(image), policies, host)}
      onDelete={deleteImages}
      leading={workspace.running ? <LiveRunProgress sessionId={workspace.sessionId} onCancel={workspace.cancelRun} cancelling={workspace.busy} /> : null}
      remember
      followViewer
      empty={query
        ? <EmptyState variant="inline" title={`No images match “${query}”.`} className="m-2" />
        : <EmptyState icon={Images} title="Nothing here yet" className="m-2">
            Tell the agent (right panel) what to make: any subject, any style. Every image lands here with its prompt, seed and tags in its metadata.
          </EmptyState>}
    />
    </PictureDropZone>

    <DeleteSessionDialog sessionId={confirmSession ? session.id : null} onClose={() => setConfirmSession(false)} />
  </div>
}

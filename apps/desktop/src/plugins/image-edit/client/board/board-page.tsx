import { useQuery, useQueryClient } from '@tanstack/react-query'
import { editPictureRef } from '~/plugins/image-edit/contracts/picture'
import { Download, ImageUp, Maximize2, Pencil, Sparkles, SquareDashedMousePointer, Trash2, Undo2 } from 'lucide-react'
import { type FormEvent, useCallback, useMemo, useState } from 'react'
import { PictureDropZone } from '~/components/pictures/drag'
import { ErrorLine } from '~/components/ui/alert'
import type { ContextMenuItem } from '~/components/ui/context-menu'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Button } from '~/components/ui/button'
import { errorMessage, plural } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { usePolicies } from '~/lib/policies/context'
import { imageDetailCapability } from '~/lib/plugins/capabilities/image-detail'
import { usePluginHost } from '~/lib/plugins/host/context'
import type { ImageJob } from '~/lib/image-runs/types'
import type { DraggedPicture } from '~/lib/pictures/types'
import { addPictures, editBoardQuery, editImageUrl, renameEditStack, runEditWork } from '~/plugins/image-edit/client/api'
import { BatchDialog } from '~/plugins/image-edit/client/boards/board-dialogs'
import { deleteWithUndo, dismissDeleteError, undoDelete, usePendingDeletes } from '~/plugins/image-edit/client/state/pending-deletes'
import type { EditStackSummary } from '~/plugins/image-edit/contracts/types'
import { StackGrid } from '~/plugins/image-edit/client/gallery/stack-grid'
import { refsOf } from '~/plugins/image-edit/client/add-from-imports'
import { StackPanel } from '~/plugins/image-edit/client/stack/stack-panel'
import { useBoardState } from '~/plugins/image-edit/client/state/board-state'
import { filterStacks } from '~/plugins/image-edit/domain/stacks'
import { BoardToolbar, EmptyBoard } from './board-toolbar'

const NO_JOBS: ReadonlyMap<string, ImageJob> = new Map()

/** Saves a picture as a file: the version's full picture under the stack's name. */
function download(boardId: string, stack: EditStackSummary) {
  if (!stack.face) return
  const link = document.createElement('a')
  link.href = editImageUrl(boardId, stack.id, stack.face.versionId)
  link.download = `${stack.name.replace(/[\\/:*?"<>|]+/g, ' ').trim() || 'image'} ${stack.face.width}x${stack.face.height}.png`
  link.click()
}

/** Renames one picture (the right-click menu's Rename…). */
function RenameDialog({ boardId, stack, onClose }: { boardId: string; stack: EditStackSummary | null; onClose(): void }) {
  const queryClient = useQueryClient()
  const [name, setName] = useState(stack?.name ?? '')
  const { busy, error, run } = useAction()
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (!stack || !name.trim()) return
    void run(async () => {
      await renameEditStack({ data: { boardId, stackId: stack.id, name: name.trim() } })
      void queryClient.invalidateQueries({ queryKey: ['edit-board', boardId] })
      onClose()
    })
  }
  return <Modal open={stack !== null} onOpenChange={(open) => { if (!open) onClose() }} width="sm" title="Rename picture" description="The name shows under the picture and in what the agent sees.">
    <ModalForm onSubmit={submit} onCancel={onClose} submitLabel="Rename" busy={busy} disabled={!name.trim()} error={error}>
      <Input autoFocus aria-label="Name" value={name} onChange={(event) => setName(event.target.value)} onFocus={(event) => event.currentTarget.select()} />
    </ModalForm>
  </Modal>
}

/** The center of /image/edit/bulk/$boardId: the board's gallery of stacks, with the stack panel open over it. */
/** A board's own pictures: dropping one back onto its board does nothing. */
const BOARD_SOURCES = ['edit-version']

export function BoardPage({ params }: { params: Record<string, string> }) {
  const boardId = params.boardId ?? ''
  const host = usePluginHost()
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const result = useQuery({ ...editBoardQuery(boardId), enabled: Boolean(boardId) })
  const state = useBoardState(boardId)
  const [adding, setAdding] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const data = result.data
  const { refetch } = result
  const retry = useCallback(() => { void refetch() }, [refetch])
  const clearError = useCallback(() => setError(null), [])

  const refresh = useCallback(() => Promise.all([
    queryClient.invalidateQueries({ queryKey: ['edit-board', boardId] }),
    queryClient.invalidateQueries({ queryKey: ['edit-boards'] }),
  ]), [queryClient, boardId])

  // pictures dropped on the board or chosen with Add from imports are copied in, each a stack of its own
  const addDropped = useCallback(async (pictures: DraggedPicture[]) => {
    if (!pictures.length) return
    setError(null)
    setAdding(true)
    try {
      await addPictures({ data: { boardId, pictures: refsOf(pictures) } })
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      setAdding(false)
      void refresh()
    }
  }, [boardId, refresh])

  const deletes = usePendingDeletes(boardId)
  // pictures being deleted (their Undo is still open) are already gone from the gallery
  const stacks = useMemo(() => data?.stacks.filter((stack) => !deletes.hidden.has(stack.id)), [data?.stacks, deletes.hidden])
  const visible = useMemo(() => stacks ? filterStacks(stacks, state.filter) : [], [stacks, state.filter])
  const order = useMemo(() => visible.map((stack) => stack.id), [visible])
  const jobs = useMemo(() => {
    const running = data?.queue.running.filter((item) => item.job)
    return running?.length ? new Map(running.map((item) => [item.versionId, item.job!] as const)) : NO_JOBS
  }, [data?.queue.running])
  const edge = (policies.ui.gallery.sizes.find((item) => item.label === state.sizeLabel) ?? policies.ui.gallery.sizes[0]!).edge
  const { setOpenStack, toggleSelected, setSelected, clearSelected } = state
  const openStack = stacks?.some((stack) => stack.id === state.openStack) ? state.openStack : null
  const onOpen = useCallback((stackId: string) => setOpenStack(stackId), [setOpenStack])
  const onClose = useCallback(() => setOpenStack(null), [setOpenStack])
  const onSelect = useCallback((stackId: string, mode: 'single' | 'toggle' | 'range') => toggleSelected(stackId, mode, order), [toggleSelected, order])
  const onSelectAll = useCallback(() => setSelected(order), [setSelected, order])

  // deleting: gone from the gallery at once, deleted for good once the Undo bar has gone
  const onDelete = useCallback((stackIds: readonly string[]) => {
    if (!stackIds.length) return
    const names = stackIds.map((id) => data?.stacks.find((stack) => stack.id === id)?.name).filter(Boolean)
    deleteWithUndo(boardId, stackIds, stackIds.length === 1 && names[0] ? `Deleted "${names[0]}"` : `Deleted ${plural(stackIds.length, 'picture')}`, () => void refresh())
    setSelected(state.selected.filter((id) => !stackIds.includes(id)))
    if (state.openStack && stackIds.includes(state.openStack)) setOpenStack(null)
  }, [boardId, data?.stacks, refresh, setSelected, state.selected, state.openStack, setOpenStack])

  // the right-click menu: for the stacks it was opened on (the selection), or the empty space
  const [batch, setBatch] = useState<{ kind: 'enhance' | 'resize'; stackIds: readonly string[] } | null>(null)
  const [renaming, setRenaming] = useState<EditStackSummary | null>(null)
  const enhanceNow = useCallback(async (stackIds: readonly string[]) => {
    setError(null)
    try {
      await runEditWork({ data: { boardId, work: stackIds.map((stackId) => ({ stackId, request: { operation: 'enhance', size: '2x', fit: 'contain', strength: policies.edit.enhance.strength } })) } })
    } catch (cause) { setError(errorMessage(cause)) } finally { void refresh() }
  }, [boardId, policies.edit.enhance.strength, refresh])
  const menu = useCallback((stackIds: readonly string[]): ContextMenuItem[] => {
    if (!stackIds.length) return order.length ? [{ label: 'Select all', icon: SquareDashedMousePointer, hint: 'Ctrl+A', onSelect: onSelectAll }] : []
    const one = stackIds.length === 1 ? data?.stacks.find((stack) => stack.id === stackIds[0]) : undefined
    const count = plural(stackIds.length, 'picture')
    // Send to Detail takes each picture as it shows now (its pick); pictures without one yet are left out
    const detail = host.capabilities.get(imageDetailCapability)
    const faces = (data?.stacks ?? []).filter((stack) => stackIds.includes(stack.id) && stack.face)
      .map((stack) => ({ kind: 'picture' as const, ref: editPictureRef(boardId, stack.id, stack.face!.versionId), label: stack.name }))
    return [
      ...(one ? [{ label: 'Open', icon: Maximize2, hint: 'Enter', onSelect: () => onOpen(one.id) }, null] : []),
      { label: one ? 'Enhance 2× (improved version)' : `Enhance ${count} 2× (improved versions)`, icon: Sparkles, onSelect: () => void enhanceNow(stackIds) },
      { label: one ? 'Enhance…' : `Enhance ${count}…`, icon: Sparkles, onSelect: () => setBatch({ kind: 'enhance', stackIds }) },
      { label: one ? 'Resize…' : `Resize ${count}…`, icon: Maximize2, onSelect: () => setBatch({ kind: 'resize', stackIds }) },
      ...(detail && faces.length ? [{ label: one ? 'Send to Detail…' : `Send ${plural(faces.length, 'picture')} to Detail…`, icon: ImageUp, onSelect: () => detail.open(faces) }] : []),
      null,
      ...(one ? [
        { label: 'Rename…', icon: Pencil, onSelect: () => setRenaming(one) },
        { label: 'Download', icon: Download, disabled: !one.face, onSelect: () => download(boardId, one) },
        null,
      ] : []),
      { label: one ? 'Delete' : `Delete ${count}`, icon: Trash2, hint: 'Del', destructive: true, onSelect: () => onDelete(stackIds) },
    ]
  }, [order.length, data?.stacks, boardId, host, onOpen, onSelectAll, enhanceNow, onDelete])

  if (result.error) {
    return <ErrorLine variant="page" message={errorMessage(result.error)} onRetry={retry} />
  }
  if (!data) return result.isPending ? <LoadingLine what="board" className="p-8" /> : <EmptyState variant="inline" title="This board no longer exists." className="m-8" />

  return <PictureDropZone onDrop={addDropped} own={{ sources: BOARD_SOURCES, container: boardId }} label="Drop pictures to add them to this board" className="flex h-full min-h-0 flex-col">
    <BoardToolbar board={data.board} stacks={stacks ?? []} queue={data.queue} state={state} adding={adding} onAdd={addDropped} onError={setError} onDelete={onDelete} />
    <div className="relative min-h-0 flex-1">
      <StackGrid boardId={boardId} stacks={visible} edge={edge} selected={state.selected} jobs={jobs} onOpen={onOpen} onSelect={onSelect}
        onSelectAll={onSelectAll} onClear={clearSelected} onSetSelection={setSelected} onDelete={onDelete} menu={menu}
        empty={stacks?.length ? <EmptyState variant="inline" title="No pictures match this filter." className="m-8" /> : <EmptyBoard />} />
      {openStack ? <StackPanel boardId={boardId} stackId={openStack} jobs={jobs} onClose={onClose} onOpenStack={onOpen} /> : null}
      {/* notices float over the gallery, so it never moves for them */}
      <div className="pointer-events-none absolute inset-x-0 bottom-4 z-30 flex flex-col items-center gap-2 px-4">
        <ErrorLine variant="banner" message={error} onClear={clearError} className="pointer-events-auto max-w-xl bg-popover shadow-xl" />
        {deletes.pending || deletes.error
          ? <div role="status" className="pointer-events-auto flex items-center gap-3 rounded-lg border border-border bg-popover px-3 py-2 text-ui text-popover-foreground shadow-xl">
              {deletes.pending
                ? <><span>{deletes.pending.label}</span><Button size="xs" variant="outline" onClick={() => { undoDelete(boardId); void refresh() }}><Undo2 className="size-3" />Undo</Button></>
                : <><span className="text-destructive">Deleting failed: {deletes.error}</span><Button size="xs" variant="ghost" onClick={() => dismissDeleteError(boardId)}>Dismiss</Button></>}
            </div>
          : null}
      </div>
    </div>
    {batch ? <BatchDialog kind={batch.kind} open onOpenChange={(open) => { if (!open) setBatch(null) }} boardId={boardId} stackIds={batch.stackIds} onDone={clearSelected} /> : null}
    <RenameDialog key={renaming?.id ?? 'none'} boardId={boardId} stack={renaming} onClose={() => setRenaming(null)} />
  </PictureDropZone>
}

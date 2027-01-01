import { useQueryClient } from '@tanstack/react-query'
import { editPictureRef } from '~/plugins/image-edit/contracts/picture'
import { ImagePlus, ImageUp, LoaderCircle, type LucideIcon, Maximize2, Sparkles, Square, Trash2, TriangleAlert, X } from 'lucide-react'
import { type ReactNode, useEffect, useState } from 'react'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Select } from '~/components/ui/select'
import { Tip } from '~/components/ui/tooltip'
import { errorMessage, plural } from '~/lib/format'
import { imageDetailCapability } from '~/lib/plugins/capabilities/image-detail'
import { usePluginHost } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import type { DraggedPicture } from '~/lib/pictures/types'
import { cn } from '~/lib/utils'
import { cancelEditWork, updateEditBoard } from '~/plugins/image-edit/client/api'
import { BatchDialog } from '~/plugins/image-edit/client/boards/board-dialogs'
import { AddFromImports } from '~/plugins/image-edit/client/add-from-imports'
import type { BoardState } from '~/plugins/image-edit/client/state/board-state'
import type { EditBoard, EditQueueState, EditStackFilter, EditStackSummary } from '~/plugins/image-edit/contracts/types'

export const FILTER_LABELS: Record<EditStackFilter, string> = {
  all: 'All', file: 'Dropped (old)', library: 'Added from pictures', split: 'Split', edited: 'Edited', queued: 'Queued', failed: 'Failed',
}

const SIZE_NAMES: Record<string, string> = { S: 'Small', M: 'Medium', L: 'Large' }

/** Buttons joined into one control: one border, a line between them. */
function Group({ label, className, children }: { label: string; className?: string; children: ReactNode }) {
  return <div role="group" aria-label={label} className={cn('flex h-7 shrink-0 items-stretch overflow-hidden rounded-md border border-border bg-background [&>*+*]:border-l [&>*+*]:border-border', className)}>{children}</div>
}

/** One button of a group: an icon (or a short text), what it does in its tooltip. */
function GroupButton({ label, keys, icon: Icon, pressed, destructive, onClick, className, children }: {
  label: string; keys?: string; icon?: LucideIcon; pressed?: boolean; destructive?: boolean; onClick(): void; className?: string; children?: ReactNode
}) {
  return <Tip label={label} keys={keys}>
    <button type="button" aria-label={label} aria-pressed={pressed} onClick={onClick}
      className={cn(
        'flex min-w-7 items-center justify-center px-1.5 text-muted-foreground outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:bg-accent',
        pressed && 'bg-accent text-foreground',
        destructive && 'text-destructive hover:text-destructive',
        className,
      )}>
      {Icon ? <Icon className="size-3.5" /> : null}{children}
    </button>
  </Tip>
}

/**
 * The board's header, one row that never changes height (the gallery below never moves): its name; its counts, which
 * give way first when the row is narrow; what is going on (importing, the queue with Stop, failures); what can be done
 * with the selected pictures, in place while some are selected; the filter; adding pictures; the tile size.
 */
export function BoardToolbar({ board, stacks, queue, state, adding, onAdd, onError, onDelete }: {
  board: EditBoard
  stacks: readonly EditStackSummary[]
  queue: EditQueueState
  state: BoardState
  /** pictures being copied in */
  adding: boolean
  /** Deletes these pictures (with a moment to undo). */
  onDelete(stackIds: readonly string[]): void
  /** The pictures chosen with Add from imports. */
  onAdd(pictures: DraggedPicture[]): void
  onError: (message: string) => void
}) {
  const host = usePluginHost()
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const sizes = policies.ui.gallery.sizes
  const [name, setName] = useState(board.name)
  useEffect(() => { setName(board.name) }, [board.id, board.name])
  const [batch, setBatch] = useState<'enhance' | 'resize' | null>(null)
  const [stopping, setStopping] = useState(false)
  const detail = host.capabilities.get(imageDetailCapability)
  const selected = state.selected.filter((id) => stacks.some((stack) => stack.id === id))
  const edited = stacks.filter((stack) => stack.versions > 1).length
  const busy = queue.running.length + queue.queued

  const refresh = () => Promise.all([
    queryClient.invalidateQueries({ queryKey: ['edit-board', board.id] }),
    queryClient.invalidateQueries({ queryKey: ['edit-boards'] }),
  ])
  function rename() {
    const next = name.trim()
    if (!next || next === board.name) { setName(board.name); return }
    updateEditBoard({ data: { boardId: board.id, name: next } }).then(refresh, (cause) => { setName(board.name); onError(errorMessage(cause)) })
  }
  async function stop() {
    setStopping(true)
    try { await cancelEditWork({ data: { boardId: board.id } }); await refresh() } catch (cause) { onError(errorMessage(cause)) } finally { setStopping(false) }
  }

  return <header className="@container/toolbar flex h-11 shrink-0 items-center gap-1.5 overflow-hidden border-b border-border px-2">
    <Input aria-label="Board name" title={board.name} value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)}
      onBlur={rename} onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); if (event.key === 'Escape') { setName(board.name); event.currentTarget.blur() } }}
      className="h-7 w-44 min-w-16 shrink border-transparent bg-transparent px-1.5 text-ui font-semibold shadow-none hover:border-input focus-visible:border-input" />

    <span className="min-w-0 flex-1 truncate text-small text-muted-foreground tabular-nums">{plural(stacks.length, 'picture')}{edited ? ` · ${edited} edited` : ''}</span>
    {adding ? <span role="status" className="flex shrink-0 items-center gap-1 text-small text-primary"><LoaderCircle className="size-3 animate-spin" />Adding pictures</span> : null}
    {busy
      ? <span role="status" className="flex h-7 shrink-0 items-center gap-1 rounded-md border border-primary/25 bg-primary/5 pr-0.5 pl-1.5 text-small text-primary">
          <LoaderCircle className="size-3 animate-spin" />
          <Tip label={`${queue.running.length} running, ${queue.queued} waiting`}><span className="tabular-nums">{busy}<span className="hidden @xl/toolbar:inline"> queued</span></span></Tip>
          <Tip label="Stop all work on this board">
            <button type="button" aria-label="Stop all work on this board" disabled={stopping} onClick={() => void stop()}
              className="flex size-5 items-center justify-center rounded text-primary outline-none hover:bg-primary/10 focus-visible:bg-primary/10 disabled:opacity-50"><Square className="size-2.5 fill-current" /></button>
          </Tip>
        </span>
      : null}
    {queue.failed
      ? <Tip label="Show the pictures with a failed version">
          <button type="button" onClick={() => state.setFilter('failed')} className="flex h-7 shrink-0 items-center gap-1 rounded-md px-1.5 text-small text-destructive outline-none hover:bg-destructive/10 focus-visible:bg-destructive/10"><TriangleAlert className="size-3" />{queue.failed}</button>
        </Tip>
      : null}

    {selected.length
      ? <Group label="Selected pictures" className="border-primary/40">
          <span className="flex items-center bg-primary/10 px-2 text-small font-medium text-primary tabular-nums">{selected.length} selected</span>
          <GroupButton label={`Enhance ${plural(selected.length, 'picture')}…`} icon={Sparkles} onClick={() => setBatch('enhance')} />
          <GroupButton label={`Resize ${plural(selected.length, 'picture')}…`} icon={Maximize2} onClick={() => setBatch('resize')} />
          {detail ? <GroupButton label={`Send ${plural(selected.length, 'picture')} to Detail…`} icon={ImageUp} onClick={() => detail.open(selected.flatMap((id) => {
            const stack = stacks.find((item) => item.id === id)
            return stack?.face ? [{ kind: 'picture' as const, ref: editPictureRef(board.id, stack.id, stack.face.versionId), label: stack.name }] : []
          }))} /> : null}
          <GroupButton label={`Delete ${plural(selected.length, 'picture')} (undo for a few seconds)`} keys="Del" icon={Trash2} destructive onClick={() => onDelete(selected)} />
          <GroupButton label="Clear the selection" keys="Esc" icon={X} onClick={state.clearSelected} />
        </Group>
      : null}

    <Tip label="Show which pictures">
      <div className="w-32 min-w-20 shrink">
        <Select aria-label="Show" className="h-7 pl-2 text-small" value={state.filter} onChange={(event) => state.setFilter(event.target.value as EditStackFilter)}>
          {(Object.keys(FILTER_LABELS) as EditStackFilter[]).map((filter) => <option key={filter} value={filter}>{FILTER_LABELS[filter]}</option>)}
        </Select>
      </div>
    </Tip>
    <Group label="Add pictures" className="items-center px-0.5">
      <AddFromImports onPick={onAdd} title="Add pictures from imports" max={policies.edit.batchMax} disabled={adding} />
    </Group>
    <Group label="Tile size">
      {sizes.map((item) => <GroupButton key={item.label} label={`${SIZE_NAMES[item.label] ?? item.label} tiles`} pressed={state.sizeLabel === item.label} onClick={() => state.setSizeLabel(item.label)} className="min-w-6 px-1">
        <span className="text-[10px] font-semibold">{item.label}</span>
      </GroupButton>)}
    </Group>

    {batch ? <BatchDialog kind={batch} open onOpenChange={(open) => { if (!open) setBatch(null) }} boardId={board.id} stackIds={selected} onDone={state.clearSelected} /> : null}
  </header>
}

/** Used by the empty gallery: the same Import prompt in words. */
export function EmptyBoard() {
  return <EmptyState icon={ImagePlus} title="Drop pictures here" className="m-8">
    Drag pictures here from Image › Import, Image › Make or another board, or use Add from imports. Then edit, fill, resize and enhance them here or ask the edit agent.
  </EmptyState>
}

import { useQuery } from '@tanstack/react-query'
import { Images } from 'lucide-react'
import { type MutableRefObject, useCallback, useMemo, useRef, useState } from 'react'
import { PickDialog, type PickBodyApi, type PickItem } from '~/components/pictures/pick-dialog'
import { EmptyState } from '~/components/ui/empty-state'
import { cn } from '~/lib/utils'
import { imageSessionsQuery } from '~/plugins/image-edit/make/client/api'
import { type GalleryImage, ScratchImageGrid } from '~/plugins/image-edit/make/client/gallery/image-grid'
import type { ImageSessionSummary } from '~/plugins/image-edit/make/contracts/types'

export type PickedScratchImage = { sessionId: string; imageId: string; label: string; sessionName: string }

const NO_ITEMS: readonly PickItem[] = []

/** A picked image's key in the dialog: its session and its id. */
const keyOf = (sessionId: string, imageId: string) => `${sessionId}/${imageId}`

function SessionButton({ id, label, count, selected, onSelect }: { id: string | null; label: string; count?: number; selected: boolean; onSelect: (id: string | null) => void }) {
  return <button type="button" onClick={() => onSelect(id)} aria-pressed={selected}
    className={cn('flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-small', selected ? 'bg-accent text-foreground' : 'text-muted-foreground hover:bg-muted hover:text-foreground')}>
    <Images className="size-3.5 shrink-0" /><span className="min-w-0 flex-1 truncate">{label}</span>{count !== undefined ? <span className="text-[10px] tabular-nums">{count}</span> : null}
  </button>
}

/** The picker's own list: the sessions at the left, the paged grid of the one chosen (or all) beside them. */
function PickerBody({ api, sessions, known }: { api: PickBodyApi; sessions: readonly ImageSessionSummary[] | undefined; known: MutableRefObject<Map<string, PickedScratchImage>> }) {
  const { picked, toggle, query } = api
  const [sessionId, setSessionId] = useState<string | null>(null)
  const pickedIds = useMemo(() => new Set([...picked].map((key) => key.slice(key.indexOf('/') + 1))), [picked])
  const onOpen = useCallback((image: GalleryImage) => {
    const key = keyOf(image.sessionId, image.id)
    known.current.set(key, { sessionId: image.sessionId, imageId: image.id, label: image.label, sessionName: image.sessionName })
    toggle(key)
  }, [known, toggle])
  return <>
    <nav aria-label="Sessions" className="w-52 shrink-0 space-y-0.5 overflow-y-auto border-r border-border p-2">
      <SessionButton id={null} label="All sessions" selected={sessionId === null} onSelect={setSessionId} />
      {(sessions ?? []).map((session) => <SessionButton key={session.id} id={session.id} label={session.name} count={session.imageCount} selected={sessionId === session.id} onSelect={setSessionId} />)}
      {sessions && !sessions.length ? <EmptyState variant="inline" title="No sessions yet." className="m-1">Make images in Image › Make first.</EmptyState> : null}
    </nav>
    <ScratchImageGrid
      key={sessionId ?? 'all'}
      className="flex-1"
      sessionId={sessionId}
      query={query}
      edge={170}
      showSessionNames={!sessionId}
      onOpen={onOpen}
      selectedIds={pickedIds}
      empty={<EmptyState variant="inline" title={query ? 'No images match.' : 'No images here yet.'} className="m-4" />}
    />
  </>
}

/**
 * Pick images from Image › Make: browse every session or one, filter
 * by words or id, select up to `max` images. Used by the hero studio to attach
 * images to the hero agent or to start a hero from one.
 */
export function ScratchImagePicker({ open, onOpenChange, onPick, max = 1, title, confirmLabel }: {
  open: boolean
  onOpenChange: (open: boolean) => void
  onPick: (images: PickedScratchImage[]) => void
  max?: number
  title: string
  confirmLabel: string
}) {
  const sessions = useQuery({ ...imageSessionsQuery, enabled: open })
  // what each picked key stands for, remembered as the grid hands the images over
  const known = useRef(new Map<string, PickedScratchImage>())
  const confirm = useCallback((keys: readonly string[]) => {
    onPick(keys.flatMap((key) => known.current.get(key) ?? []))
  }, [onPick])
  return <PickDialog
    open={open}
    onOpenChange={onOpenChange}
    title={title}
    description="Choose images from your Make sessions."
    confirmLabel={confirmLabel}
    items={NO_ITEMS}
    max={max}
    search
    body={(api) => <PickerBody api={api} sessions={sessions.data} known={known} />}
    onPick={confirm}
  />
}

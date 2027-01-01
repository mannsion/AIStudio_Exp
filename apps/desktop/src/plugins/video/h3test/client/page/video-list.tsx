import { ArrowDown, ArrowUp, Copy, FastForward, Film, Link2, Palette, Plus, RefreshCw, Scissors, Trash2, Unlink } from 'lucide-react'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { errorMessage } from '~/lib/format'
import { scratchCalls } from '~/plugins/video/scratch/client/calls'
import { type DragEvent, useCallback, useEffect, useRef, useState } from 'react'
import { PICTURE_REST_MS } from '~/components/pictures/drag'
import { PICTURE_MIME } from '~/lib/pictures/drag'
import { Button } from '~/components/ui/button'
import { cn } from '~/lib/utils'
import { useQueryClient } from '@tanstack/react-query'
import { scratchMediaSrc, scratchTakeSrc, scratchViewQuery } from '~/plugins/video/scratch/client/api'
import type { ScratchView } from '~/plugins/video/scratch/contracts/types'
import { useScratchActions, useScratchSelect } from '~/plugins/video/scratch/client/state/scratch-context'
import { takeOfKey } from '~/plugins/video/scratch/domain/clip'
import { activeOutput } from '~/plugins/video/scratch/domain/rows'
import { ConfirmDelete } from '../output/output-pane'
import { flushPrompt, promptText } from './prompt-editor'

/**
 * The active video, kept in the session so Bit works on the same one (he can switch it too), else the first (there is always one).
 * A click switches at once: the pick leads until the session agrees, and gives way as soon as anything else moves the active video
 * (Bit switching it, the row deleted), so it never sticks on a video that is gone. Saving it never holds the switch up: it goes out
 * on its own instead of through the page's change (whose queue, busy flag and session re-read list every take and media file of the
 * test), and the session is patched with the new active video rather than read again.
 */
export function useOpenVideo(): [string | null, (rowId: string) => void] {
  const saved = useScratchSelect((data) => data.session.rows.find((row) => row.id === data.session.activeRowId)?.id ?? data.session.rows[0]?.id ?? null)
  const { sessionId } = useScratchActions()
  const queryClient = useQueryClient()
  const [pick, setPick] = useState<{ row: string; was: string | null } | null>(null)
  const open = pick && (saved === pick.row || saved === pick.was) ? pick.row : saved
  const choose = useCallback((rowId: string) => {
    setPick({ row: rowId, was: saved })
    void scratchCalls.change(sessionId, { kind: 'active', rowId }).then(() => {
      queryClient.setQueryData(scratchViewQuery(sessionId).queryKey, (current: ScratchView | null | undefined) =>
        current ? { ...current, session: { ...current.session, activeRowId: rowId } } : current)
    }, () => undefined)
  }, [queryClient, saved, sessionId])
  return [open, choose]
}

/** A video's tile picture: its active take's poster, else its start picture, else its first reference picture; null for none. */
function useTileImage(rowId: string): string | null {
  const { sessionId } = useScratchActions()
  return useScratchSelect((data) => {
    const row = data.session.rows.find((one) => one.id === rowId)
    if (!row) return null
    const take = activeOutput(row, data.takes)
    if (take?.files.poster) return scratchTakeSrc(sessionId, take.id, 'poster')
    const picture = [row.first, ...row.media.pictures.map((one) => one.key)].find((key): key is string => typeof key === 'string' && !takeOfKey(key))
    return picture ? scratchMediaSrc(sessionId, picture, { thumb: true }) : null
  })
}

function VideoTile({ rowId, index, count, open, busy, onOpen, onDragRest, onMove, onCopy, onContinue, onRecutStart, onRecutLook, onFollow, onRedo, onDelete }: {
  rowId: string; index: number; count: number; open: boolean; busy: boolean
  onOpen: () => void; onDragRest: () => void; onMove: (to: number) => void; onCopy: () => void
  onContinue: () => void; onRecutStart: () => void; onRecutLook: () => void; onFollow: (follow: boolean) => void; onRedo: () => void; onDelete: () => void
}) {
  const image = useTileImage(rowId)
  const linked = useScratchSelect((data) => data.session.rows.find((row) => row.id === rowId)?.linked !== false) && index > 0
  // a picture or file held still over the tile opens it on its inputs (timers only: no state while a drag moves)
  const rest = useRef<number | null>(null)
  const stopRest = () => { if (rest.current !== null) { window.clearTimeout(rest.current); rest.current = null } }
  const onDragEnter = (event: DragEvent<HTMLLIElement>) => {
    const types = [...event.dataTransfer.types]
    if (rest.current !== null || !(types.includes(PICTURE_MIME) || types.includes('Files'))) return
    rest.current = window.setTimeout(() => { rest.current = null; onDragRest() }, PICTURE_REST_MS)
  }
  const onDragLeave = (event: DragEvent<HTMLLIElement>) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) stopRest() }
  useEffect(() => () => { if (rest.current !== null) window.clearTimeout(rest.current) }, [])
  const icon = 'size-6 bg-black/60 text-white hover:bg-black hover:text-white'
  const menu: ContextMenuItem[] = [
    { label: 'Continue into a new video', icon: FastForward, disabled: busy, onSelect: onContinue },
    { label: 'Copy into a new video', icon: Copy, disabled: busy, onSelect: onCopy },
    null,
    { label: count > index + 1 ? `Rerender from here (this and the ${count - index - 1} after it)` : 'Rerender this video', icon: RefreshCw, disabled: busy, onSelect: onRedo },
    null,
    { label: linked ? `Follows video ${index}: stop following` : `Follow video ${index} (start frame, references, look)`, icon: linked ? Unlink : Link2, disabled: busy || index === 0, onSelect: () => onFollow(!linked) },
    { label: `Recut from video ${index}: last frame, audio and look`, icon: Scissors, disabled: busy || index === 0, onSelect: onRecutStart },
    { label: 'Recut look from video 1', icon: Palette, disabled: busy || index === 0, onSelect: onRecutLook },
    null,
    { label: 'Move up', icon: ArrowUp, disabled: busy || index === 0, onSelect: () => onMove(index - 1) },
    { label: 'Move down', icon: ArrowDown, disabled: busy || index === count - 1, onSelect: () => onMove(index + 1) },
    null,
    { label: 'Delete video and its takes', icon: Trash2, destructive: true, disabled: busy || count < 2, onSelect: onDelete },
  ]
  return <ContextMenu items={menu}><li className="group relative" onDragEnter={onDragEnter} onDragLeave={onDragLeave} onDrop={stopRest}>
    <button type="button" onClick={onOpen} aria-current={open} aria-label={`Video ${index + 1}`}
      className={cn('relative block aspect-video w-full overflow-hidden rounded-md bg-neutral-900 outline-none focus-visible:ring-2 focus-visible:ring-ring', open ? 'ring-2 ring-emerald-500' : 'opacity-80 hover:opacity-100')}>
      {image ? <img src={image} alt="" draggable={false} className="size-full object-cover" /> : <Film className="absolute inset-0 m-auto size-6 text-muted-foreground" />}
      <span className="absolute bottom-1 left-1 flex items-center gap-1 rounded bg-black/70 px-1.5 text-xs leading-5 font-semibold text-white tabular-nums">{index + 1}{linked ? <Link2 className="size-3" aria-label={`follows video ${index}`} /> : null}</span>
    </button>
    <div className="absolute top-1 right-1 flex gap-0.5 opacity-0 group-hover:opacity-100 focus-within:opacity-100">
      <Button variant="ghost" size="icon" className={icon} disabled={busy || index === 0} title="Move up" aria-label="Move up" onClick={() => onMove(index - 1)}><ArrowUp className="size-3.5" /></Button>
      <Button variant="ghost" size="icon" className={icon} disabled={busy || index === count - 1} title="Move down" aria-label="Move down" onClick={() => onMove(index + 1)}><ArrowDown className="size-3.5" /></Button>
      <Button variant="ghost" size="icon" className={icon} disabled={busy} title="Copy this setup into a new video" aria-label="Copy this setup into a new video" onClick={onCopy}><Copy className="size-3.5" /></Button>
      {count > 1 && !busy ? <ConfirmDelete label="Delete this video and all its takes" onDelete={onDelete} /> : null}
    </div>
  </li></ContextMenu>
}

/** The test's videos down the left: each one setup with its own takes; open, add, copy, reorder and delete them. */
export function VideoList({ open, onOpen, onDragRest }: { open: string; onOpen: (rowId: string) => void; onDragRest: (rowId: string) => void }) {
  const ids = useScratchSelect((data) => data.session.rows.map((row) => row.id).join(','))
  const rows = ids ? ids.split(',') : []
  const { sessionId, addRow, setRow, removeRow, moveRow, read, notify, setError } = useScratchActions()
  const [busy, setBusy] = useState(false)
  const work = async (body: () => Promise<void>) => { setBusy(true); try { await body() } finally { setBusy(false) } }

  // a blank video and a copy stand on their own (they follow nothing until the user says so)
  const add = () => work(async () => { const id = await addRow(rows.at(-1) ?? null); if (id) { await setRow(id, { linked: false }); onOpen(id) } })
  const copy = (rowId: string) => work(async () => {
    await flushPrompt(rowId)
    const from = read().session.rows.find((row) => row.id === rowId)
    // a copy goes at the end with the same words (the prompt as its box holds it, typing included), pictures and inputs; no takes
    const words = from ? { ...structuredClone(from.words), raw: promptText(rowId) ?? from.words.raw } : null
    const id = from && words ? await addRow(read().session.rows.at(-1)?.id ?? null, words) : null
    if (id && from) await setRow(id, { first: from.first, media: structuredClone(from.media), seed: from.seed, linked: false })
    if (id) onOpen(id)
  })
  // the server's H3Test moves: each says what it did, or why it could not
  const call = (body: () => Promise<unknown>, done: string) => work(async () => { try { await body(); notify(done) } catch (error) { setError(errorMessage(error)) } })
  const continueFrom = (rowId: string) => work(async () => {
    await flushPrompt(rowId)
    try { const made = await scratchCalls.continueVideo(sessionId, rowId); onOpen(made.rowId) } catch (error) { setError(errorMessage(error)) }
  })
  const remove = (rowId: string) => work(async () => {
    // deleting the open video opens the one after it, else the one before
    if (rowId === open) { const at = rows.indexOf(rowId); const next = rows[at + 1] ?? rows[at - 1]; if (next) onOpen(next) }
    await removeRow(rowId)
  })

  return <aside className="flex w-52 shrink-0 flex-col border-r border-border">
    <div className="flex h-10 shrink-0 items-center justify-between border-b border-border px-3">
      <span className="text-sm font-semibold">Videos</span>
      <Button variant="ghost" size="sm" disabled={busy} onClick={() => void add()}><Plus className="size-3.5" />New</Button>
    </div>
    <ul className="min-h-0 flex-1 space-y-2 overflow-y-auto p-2">
      {rows.map((rowId, index) => <VideoTile key={rowId} rowId={rowId} index={index} count={rows.length} open={rowId === open} busy={busy}
        onOpen={() => onOpen(rowId)} onDragRest={() => onDragRest(rowId)} onMove={(to) => void work(async () => { await moveRow(rowId, to) })} onCopy={() => void copy(rowId)} onDelete={() => void remove(rowId)}
        onContinue={() => void continueFrom(rowId)} onRecutStart={() => void work(async () => {
          try { const done = await scratchCalls.recutStart(sessionId, rowId); notify(['Cutting the new start frame', done.audios ? `${done.audios} audio reference${done.audios === 1 ? '' : 's'} brought down` : '', done.look ? 'a fresh 5 s look from video 1' : ''].filter(Boolean).join('; ')) } catch (error) { setError(errorMessage(error)) }
        })}
        onRecutLook={() => void call(() => scratchCalls.recutLook(sessionId, rowId), 'Cutting the new look reference…')}
        onRedo={() => void call(() => scratchCalls.redoFrom(sessionId, rowId), `Rendering video ${index + 1} again${index + 1 < rows.length ? ', then the ones after it' : ''}`)}
        onFollow={(follow) => void work(async () => { await setRow(rowId, { linked: follow }); notify(follow ? `Video ${index + 1} follows video ${index} now` : `Video ${index + 1} stands on its own now`) })} />)}
    </ul>
  </aside>
}

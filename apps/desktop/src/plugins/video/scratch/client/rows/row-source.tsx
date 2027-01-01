import * as Popover from '@radix-ui/react-popover'
import { usePendingFirst } from './pending-first'
import { ImageIcon, ImagePlus, LoaderCircle, WandSparkles, X } from 'lucide-react'
import { type DragEvent, type FormEvent, memo, useCallback, useEffect, useMemo, useState } from 'react'
import { PictureDropZone, startPictureDrag } from '~/components/pictures/drag'
import { pictureUrl } from '~/lib/pictures/api'
import type { DraggedPicture } from '~/lib/pictures/types'
import { ImportPicker } from '../../../client/import-picker'
import { usePluginHost } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import { mediaData, mediaPictureRef, takeLast } from '~/plugins/video/scratch/contracts/storage'
import type { MediaItem, ScratchTake } from '~/plugins/video/scratch/contracts/types'
import { takeName } from '../../domain/view'
import { scratchMediaSrc, scratchTakeSrc } from '../api'
import { MediaRun } from '../run/take-run'
import { chosenOf, rowOf, useRowStale, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { openPictureViewer, type PictureTarget } from './picture-viewer'
import { revealRow } from './selection'
import { R } from './targets'

/** A row's media boxes, side by side: 16:9 at the row's content height (228×128), what they show whole on black. */
/** The source tiles (Start, End): 16:9 and smaller than the take, 144×81. */
export const SOURCE_BOX = 'relative h-[81px] w-36 shrink-0 overflow-hidden rounded-sm bg-black'
export const MEDIA_BOX = 'relative h-32 w-[228px] shrink-0 overflow-hidden rounded-sm bg-black'
/** A box with nothing to show yet: a plain dark slot. */
export const EMPTY_BOX = 'bg-neutral-900'
const FRAME = 'absolute inset-0 size-full object-contain'
const TOOL = 'grid size-6 place-items-center rounded-md bg-black/60 text-white outline-none hover:bg-black/85 focus-visible:ring-2 focus-visible:ring-white/70'
/** How long a continued take's tile stays on screen before its last frame is asked for (it is cut once, on first ask). */
const LAST_FRAME_AFTER_MS = 400

/** A bin picture as the picture viewer shows it. */
export const pictureOf = (sessionId: string, item: MediaItem, label: string): PictureTarget => ({
  label, src: scratchMediaSrc(sessionId, item.id), download: scratchMediaSrc(sessionId, item.id, { download: true }),
  path: item.file ? mediaData(sessionId, item.id, item.file.ext) : null, ref: item.file?.ext === 'png' ? mediaPictureRef(sessionId, item.id) : null,
})

/** Make picture: a prompt for the first frame, drawn with the session's picture look at the canvas's aspect. */
function MakeFirst({ rowId, onOpenChange }: { rowId: string; onOpenChange: (open: boolean) => void }) {
  const { makeFirst, read } = useScratchActions()
  const [open, setOpen] = useState(false)
  const [prompt, setPrompt] = useState('')
  const change = (next: boolean) => {
    // the row's first shot is where the picture usually starts
    if (next) { const row = rowOf(read(), rowId); setPrompt(row?.words.shots[0]?.text ?? '') }
    setOpen(next)
    onOpenChange(next)
  }
  const submit = (event: FormEvent) => {
    event.preventDefault()
    const text = prompt.trim()
    if (!text) return
    change(false)
    void makeFirst(rowId, text)
  }
  return <Popover.Root open={open} onOpenChange={change}>
    <Popover.Trigger asChild>
      <button type="button" aria-label="Make the first frame" title="Make a picture for the first frame" className={TOOL}><WandSparkles className="size-3.5" /></button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content side="bottom" align="start" sideOffset={4} collisionPadding={8}
        className="z-50 w-80 rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg outline-none">
        <form onSubmit={submit} className="flex items-center gap-1">
          <input aria-label="What the first frame shows" value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder="The opening picture: who, where, the light"
            className="h-7 min-w-0 flex-1 rounded-sm bg-transparent px-1.5 text-small outline-none placeholder:text-muted-foreground/60 focus:bg-muted/50" />
          <button type="submit" disabled={!prompt.trim()} className="h-7 shrink-0 rounded-sm bg-primary px-2.5 text-small font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50">Make</button>
        </form>
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

/**
 * The first frame of a row that opens a scene (row 1, a new scene): the picture the scene opens on, whole in its box (a click opens it large), or a dark slot with one image
 * icon (words alone). On hover: Upload and Make picture (in the middle of an empty slot, in the corner of a picture), and Clear.
 * Pictures dropped on it (files, Image Scratchpad's pictures) become the first frame.
 */
const FirstFrame = memo(function FirstFrame({ rowId, index }: { rowId: string; index: number }) {
  const first = useScratchSelect((data) => rowOf(data, rowId)?.first ?? null)
  const media = useScratchSelect((data) => first ? data.media.get(first) : undefined)
  const { sessionId, setFirst, setRow } = useScratchActions()
  const host = usePluginHost()
  const [menu, setMenu] = useState(false)
  const [picking, setPicking] = useState(false)
  // a picture dragged here (from Image › Import, a viewer, a gallery) becomes the first frame
  const onDrop = useCallback((items: DraggedPicture[]) => { void setFirst(rowId, items) }, [setFirst, rowId])
  const pending = usePendingFirst(rowId)
  const ready = media?.state === 'ready' ? media : null
  const running = media?.state === 'running' ? media : null
  const broken = media?.state === 'failed' || (Boolean(first) && !media)
  const opens = index === 0 ? 'The string opens' : `Row ${index + 1} opens a new scene`
  const title = !first ? `${opens} on this picture (empty: from the words alone, unless Bit draws one first). With references it is pinned at 0 s. Drop a picture here, add one from imports or make one.`
    : !media ? 'The first frame is no longer in the session.'
    : media.state === 'failed' ? `The first frame failed${media.error ? `: ${media.error}` : ''}`
    : running ? 'Drawing the first frame…' : `First frame: ${media.label}. Click to open it large.`
  const tools = <>
    <button type="button" aria-label="Add the first frame from imports" title="Add from imports" onClick={() => setPicking(true)} className={TOOL}><ImagePlus className="size-3.5" /></button>
    <MakeFirst rowId={rowId} onOpenChange={setMenu} />
    {first ? <button type="button" aria-label="Clear the first frame" title="Clear: open on the words alone" onClick={() => void setRow(rowId, { first: null })} className={TOOL}><X className="size-3.5" /></button> : null}
  </>
  const items = useMemo<DraggedPicture[] | null>(() => {
    if (!ready || ready.file?.ext !== 'png') return null
    const ref = mediaPictureRef(sessionId, ready.id)
    return [{ ref, label: ready.label, thumbnailUrl: pictureUrl(ref, 256) }]
  }, [sessionId, ready?.id, ready?.label, ready?.file?.ext])
  const onDragStart = useCallback((event: DragEvent) => { if (items) startPictureDrag(event, items) }, [items])
  const onPick = useCallback((pictures: DraggedPicture[]) => { setPicking(false); void setFirst(rowId, pictures) }, [setFirst, rowId])
  return <PictureDropZone onDrop={onDrop} label="First frame" className="relative shrink-0"><div data-scratch={R.first(rowId)} title={title}
    className={cn('group/source', SOURCE_BOX, !ready && EMPTY_BOX)}>
    {pending
      ? <div className="relative size-full" title="Bringing the picture in…">
        <img src={pending} alt="" draggable={false} className={FRAME} />
        <span className="absolute right-1 bottom-1 grid size-5 place-items-center rounded-full bg-black/60"><LoaderCircle className="size-3 animate-spin text-white" /></span>
      </div>
      : ready
      ? <button type="button" data-bit-free draggable={Boolean(items)} onDragStart={onDragStart} aria-label={`Open the first frame large: ${ready.label}`} onClick={() => openPictureViewer(host, pictureOf(sessionId, ready, `Row ${index + 1} · first frame · ${ready.label}`))}
        className="absolute inset-0 cursor-zoom-in outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset">
        <img src={scratchMediaSrc(sessionId, ready.id, { thumb: true })} alt={ready.label} loading="lazy" draggable={false} className={FRAME} />
      </button>
      : running
        ? <div className="flex size-full flex-col items-center justify-center gap-1.5 text-[11px] text-neutral-400"><MediaRun media={running} />Drawing the first frame…</div>
        : <div className={cn('grid size-full place-items-center transition-opacity group-hover/source:opacity-0 group-focus-within/source:opacity-0', broken ? 'bg-destructive/20 text-destructive' : 'text-neutral-500', menu && 'opacity-0')}>
          <div className="flex flex-col items-center gap-1 text-[11px]"><ImageIcon className="size-5" />{broken ? 'Missing' : 'Start frame (optional)'}</div>
        </div>}
    <span className="pointer-events-none absolute top-1 left-1 rounded-sm bg-black/65 px-1 text-[10px] leading-4 font-medium text-white">Start</span>
    {/* a picture keeps its body for opening it: the tools sit in its corner; an empty slot has them in the middle */}
    <div className={cn('absolute flex gap-1 opacity-0 transition-opacity group-hover/source:opacity-100 focus-within:opacity-100', ready || running ? 'top-1 right-1' : 'inset-0 items-center justify-center', menu && 'opacity-100')}>
      {tools}
    </div>
    <ImportPicker open={picking} onOpenChange={setPicking} onPick={onPick} max={1} title="Add the first frame from imports" confirmLabel="Use as first frame" />
  </div></PictureDropZone>
})

/** The frame a continued take ends on (what the row opens with), whole: its poster at once, its last frame over it once the box has stayed on screen a moment. */
function EndFrame({ take }: { take: ScratchTake }) {
  const { sessionId } = useScratchActions()
  const version = take.timings.finishedAt ?? undefined
  // a box scrolled past quickly asks for nothing: the last frame is cut on first ask
  const [ask, setAsk] = useState(take.files.last)
  const [loaded, setLoaded] = useState(false)
  useEffect(() => {
    if (ask) return
    const timer = window.setTimeout(() => setAsk(true), LAST_FRAME_AFTER_MS)
    return () => window.clearTimeout(timer)
  }, [ask])
  return <>
    {take.files.poster ? <img src={scratchTakeSrc(sessionId, take.id, 'poster', { version })} alt="" loading="lazy" draggable={false} className={FRAME} /> : null}
    {ask ? <img src={scratchTakeSrc(sessionId, take.id, 'last', { version })} alt="" draggable={false} onLoad={() => setLoaded(true)} className={cn(FRAME, !loaded && 'opacity-0')} /> : null}
  </>
}

/**
 * A later row's source: the end of the chosen take of the row above (what this row continues), whole in its box; a click opens
 * that last frame large. "↳ row N" shows the row above; an amber dot when this row's chosen take was made from another take of
 * that row (render it again).
 */
const Continues = memo(function Continues({ rowId, index }: { rowId: string; index: number }) {
  const aboveId = useScratchSelect((data) => data.session.rows[index - 1]?.id ?? null)
  const source = useScratchSelect((data) => { const above = data.session.rows[index - 1]; return above ? chosenOf(data, above) : null })
  const stale = useRowStale(rowId)
  const { sessionId } = useScratchActions()
  const host = usePluginHost()
  const title = source
    ? `Continues row ${index}: the end of ${takeName(source)}${stale ? `. Its chosen take was made from another take of row ${index}: render it again.` : ''}. Click to open that frame large.`
    : `Continues row ${index}, which has no chosen take yet`
  const open = () => {
    if (!source) { if (aboveId) revealRow(aboveId); return }
    const version = source.timings.finishedAt ?? undefined
    openPictureViewer(host, {
      label: `Row ${index + 1} opens on the end of ${takeName(source)} (row ${index})`,
      src: scratchTakeSrc(sessionId, source.id, 'last', { version }), download: scratchTakeSrc(sessionId, source.id, 'last', { download: true }),
      path: takeLast(sessionId, source.id), ref: null,
    })
  }
  return <div data-scratch={R.first(rowId)} className={cn('group/source', SOURCE_BOX, !source && EMPTY_BOX)}>
    <button type="button" data-bit-free title={title} aria-label={title} onClick={open}
      className={cn('absolute inset-0 outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset', source && 'cursor-zoom-in')}>
      {source
        ? <EndFrame key={source.id} take={source} />
        : <span className="grid size-full place-items-center px-4 text-center text-[11px] text-neutral-500">Waits for row {index}</span>}
    </button>
    <button type="button" data-bit-free onClick={() => { if (aboveId) revealRow(aboveId) }} title={`Show row ${index}`} aria-label={`Show row ${index}`}
      className="absolute bottom-1 left-1 rounded-sm bg-black/65 px-1.5 text-[10px] leading-4 font-medium text-white tabular-nums outline-none hover:bg-black/85 focus-visible:ring-2 focus-visible:ring-white/70">↳ row {index}</button>
    <span className="pointer-events-none absolute top-1 left-1 rounded-sm bg-black/65 px-1 text-[10px] leading-4 font-medium text-white">Start</span>
    {stale ? <span aria-hidden className="pointer-events-none absolute top-1.5 right-1.5 size-2 rounded-full bg-amber-500 ring-2 ring-black/40" /> : null}
  </div>
})

/** The row's Start tile: the first frame of a row that opens a scene (row 1, a new scene, an H3Test video), or what a later row continues. */
export const StartTile = memo(function StartTile({ rowId, index }: { rowId: string; index: number }) {
  const opens = useScratchSelect((data) => data.session.kind === 'test' || index === 0 || rowOf(data, rowId)?.fresh === true)
  return opens ? <FirstFrame rowId={rowId} index={index} /> : <Continues rowId={rowId} index={index} />
})

/** What a row starts from, whole, for its take box to show under a first render: the picture a scene opens on, a later row's end of the take above. */
export const SourceFrame = memo(function SourceFrame({ rowId, index }: { rowId: string; index: number }) {
  const { sessionId } = useScratchActions()
  const opens = useScratchSelect((data) => index === 0 || rowOf(data, rowId)?.fresh === true)
  const picture = useScratchSelect((data) => {
    if (!opens) return null
    const first = rowOf(data, rowId)?.first
    const item = first ? data.media.get(first) : undefined
    return item?.state === 'ready' ? item.id : null
  })
  const above = useScratchSelect((data) => { if (opens) return null; const row = data.session.rows[index - 1]; return row ? chosenOf(data, row) : null })
  if (picture) return <img src={scratchMediaSrc(sessionId, picture, { thumb: true })} alt="" loading="lazy" draggable={false} className={FRAME} />
  return above ? <EndFrame key={above.id} take={above} /> : null
})

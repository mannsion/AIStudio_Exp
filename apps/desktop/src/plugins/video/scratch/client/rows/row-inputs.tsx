import * as Popover from '@radix-ui/react-popover'
import { AudioLines, Film, ImagePlus, Pencil, Plus, SlidersHorizontal, X } from 'lucide-react'
import { memo, type ReactNode, useCallback, useMemo, useState } from 'react'
import { PictureDropZone } from '~/components/pictures/drag'
import { NumberBox } from '~/components/ui/number-input'
import type { DraggedPicture } from '~/lib/pictures/types'
import { usePluginHost } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import type { H3ReferenceAudio, H3ReferencePicture } from '~/lib/video/types'
import type { MediaItem, ScratchRowMedia } from '~/plugins/video/scratch/contracts/types'
import type { PlaceRole } from '../../contracts/targets'
import { ImportPicker } from '../../../client/import-picker'
import { scratchMediaSrc } from '../api'
import { carriedRefs } from '../../domain/rows'
import { rowOf, useScratchActions, useScratchSelect } from '../state/scratch-context'
import { openPictureViewer } from './picture-viewer'
import { EMPTY_BOX, pictureOf, SOURCE_BOX, StartTile } from './row-source'
import { useHeld } from './row-chips'
import { revealRow } from './selection'
import { useWords, useWordsApi } from '../words/words-context'
import { R } from './targets'

const CONTROL_TYPES = ['pose', 'depth', 'canny', 'hed', 'mlsd', 'scribble', 'layout', 'gray'] as const

/** H3 takes this many reference pictures and guide pictures in one clip. */
const PICTURES_MAX = 9
const GUIDES_MAX = 8
const TOOL = 'grid size-6 place-items-center rounded-md bg-black/60 text-white outline-none hover:bg-black/85 focus-visible:ring-2 focus-visible:ring-white/70'
const CHIP = 'inline-flex h-5 shrink-0 items-center gap-1 rounded-sm border border-border px-1 text-[11px] whitespace-nowrap text-muted-foreground'
const LABEL = 'pointer-events-none absolute top-1 left-1 rounded-sm bg-black/65 px-1 text-[10px] leading-4 font-medium text-white'

const useMedia = (id: string | null | undefined) => useScratchSelect((data) => id ? data.media.get(id) : undefined)
/** What the row above hands down: reference pictures and audio clips, each with the row number it was placed on (memoized over the rows). */
function useCarried(rowId: string) {
  const rows = useScratchSelect((data) => data.session.rows)
  return useMemo(() => carriedRefs({ rows }, rowId), [rows, rowId])
}
const seconds = (value: number) => `${value.toFixed(1)} s`

/** A bin picture's small face, or a plain slot while it is not ready. */
function Face({ item, className }: { item: MediaItem | undefined; className?: string }) {
  const { sessionId } = useScratchActions()
  return <span className={cn('relative block shrink-0 overflow-hidden rounded-sm bg-neutral-900', className)}>
    {item?.kind === 'picture' && item.state === 'ready'
      ? <img src={scratchMediaSrc(sessionId, item.id, { thumb: true })} alt={item.label} loading="lazy" draggable={false} className="absolute inset-0 size-full object-cover" />
      : null}
  </span>
}

/**
 * A popover over the session's bin: its ready items of some kinds, one click puts one on the row; "From imports…" (pictures)
 * brings pictures in from Image › Import. The trigger is whatever the caller passes.
 */
function BinMenu({ kinds, title, onPick, onImports, children }: { kinds: MediaItem['kind'][]; title: string; onPick: (item: MediaItem) => void; onImports?: () => void; children: ReactNode }) {
  const [open, setOpen] = useState(false)
  const items = useScratchSelect((data) => data.mediaList)
  const list = open ? items.filter((item) => kinds.includes(item.kind) && item.state === 'ready') : []
  return <Popover.Root open={open} onOpenChange={setOpen}>
    <Popover.Trigger asChild>{children}</Popover.Trigger>
    <Popover.Portal>
      <Popover.Content side="bottom" align="start" sideOffset={4} collisionPadding={8}
        className="z-50 flex max-h-72 w-64 flex-col gap-0.5 overflow-auto rounded-md border border-border bg-popover p-1 text-popover-foreground shadow-lg outline-none">
        <p className="px-1.5 pt-0.5 text-[11px] font-medium text-muted-foreground">{title}</p>
        {onImports ? <button type="button" onClick={() => { setOpen(false); onImports() }} className="flex h-7 items-center gap-1.5 rounded-sm px-1.5 text-left text-small hover:bg-muted"><ImagePlus className="size-3.5" />From imports…</button> : null}
        {list.map((item) => <button key={item.id} type="button" onClick={() => { setOpen(false); onPick(item) }} className="flex h-8 items-center gap-1.5 rounded-sm px-1.5 text-left text-small hover:bg-muted">
          {item.kind === 'picture' ? <Face item={item} className="h-5 w-9" /> : item.kind === 'video' ? <Film className="size-3.5 shrink-0" /> : <AudioLines className="size-3.5 shrink-0" />}
          <span className="min-w-0 truncate">{item.label}</span>
        </button>)}
        {list.length === 0 ? <p className="px-1.5 py-1 text-[11px] text-muted-foreground">Nothing of this kind in the bin yet. Drop a picture here, or make one.</p> : null}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

/** The row's end picture (optional; with references it is pinned at the row's end, else the exact last frame): a drop zone, a click opens it large, hover adds from the bin or imports, or removes it. */
const EndTile = memo(function EndTile({ rowId }: { rowId: string }) {
  const last = useScratchSelect((data) => rowOf(data, rowId)?.media.last ?? null)
  const item = useMedia(last)
  const { sessionId, place, placePictures, unplace } = useScratchActions()
  const host = usePluginHost()
  const [picking, setPicking] = useState(false)
  const ready = item?.state === 'ready' ? item : null
  const onDrop = useCallback((items: DraggedPicture[]) => { void placePictures(rowId, items, 'last') }, [placePictures, rowId])
  const onPick = useCallback((pictures: DraggedPicture[]) => { setPicking(false); void placePictures(rowId, pictures, 'last') }, [placePictures, rowId])
  const title = !last ? 'The exact last frame of this row (optional): drop a picture here, or add one from the bin or imports.'
    : !item ? 'The end frame is no longer in the session.' : `End frame: ${item.label}. Click to open it large.`
  return <PictureDropZone onDrop={onDrop} label="End frame" className="relative shrink-0"><div data-scratch={R.last(rowId)} title={title} className={cn('group/source', SOURCE_BOX, !ready && EMPTY_BOX)}>
    {ready
      ? <button type="button" data-bit-free aria-label={`Open the end frame large: ${ready.label}`} onClick={() => openPictureViewer(host, pictureOf(sessionId, ready, `End frame · ${ready.label}`))}
        className="absolute inset-0 cursor-zoom-in outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset">
        <img src={scratchMediaSrc(sessionId, ready.id, { thumb: true })} alt={ready.label} loading="lazy" draggable={false} className="absolute inset-0 size-full object-contain" />
      </button>
      : <div className={cn('flex size-full flex-col items-center justify-center gap-1 text-[11px] transition-opacity group-hover/source:opacity-0 group-focus-within/source:opacity-0', last ? 'bg-destructive/20 text-destructive' : 'text-neutral-500')}>
        <ImagePlus className="size-5" />{last ? 'Missing' : 'End frame (optional)'}
      </div>}
    <span className={LABEL}>End</span>
    <div className={cn('absolute flex gap-1 opacity-0 transition-opacity group-hover/source:opacity-100 focus-within:opacity-100', ready ? 'top-1 right-1' : 'inset-0 items-center justify-center')}>
      <BinMenu kinds={['picture']} title="Use as the end frame" onPick={(picked) => void place(rowId, picked.id, 'last')} onImports={() => setPicking(true)}>
        <button type="button" aria-label="Add the end frame" title="Add the end frame from the bin or imports" className={TOOL}><ImagePlus className="size-3.5" /></button>
      </BinMenu>
      {last ? <button type="button" aria-label="Remove the end frame" title="Remove the end frame" onClick={() => void unplace(rowId, 'last')} className={TOOL}><X className="size-3.5" /></button> : null}
    </div>
    <ImportPicker open={picking} onOpenChange={setPicking} onPick={onPick} max={1} title="Add the end frame from imports" confirmLabel="Use as end frame" />
  </div></PictureDropZone>
})

/** A guide picture pinned at a second: its face, the time (a click types another), and remove. */
const GuideChip = memo(function GuideChip({ rowId, index, mediaId, at, length }: { rowId: string; index: number; mediaId: string; at: number; length: number }) {
  const item = useMedia(mediaId)
  const { retimeGuide, unplace } = useScratchActions()
  const [typing, setTyping] = useState(false)
  return <span className={cn(CHIP, 'pr-0.5 pl-0.5')} title={`${item?.label ?? 'Guide'} guides the picture at ${seconds(at)}`}>
    <Face item={item} className="h-4 w-7" />
    {typing
      ? <NumberBox autoFocus value={Number(at.toFixed(2))} min={0} max={length} step={0.1} ariaLabel="Guide time in seconds"
        onCommit={(value) => { if (value !== at) void retimeGuide(rowId, index, value) }} onDone={() => setTyping(false)} className="w-14" />
      : <button type="button" onClick={() => setTyping(true)} title="Click to move this guide to another second" className="tabular-nums outline-none hover:text-foreground">{seconds(at)}</button>}
    <button type="button" aria-label="Remove this guide" title="Remove this guide" onClick={() => void unplace(rowId, 'guide', index)} className="grid size-4 place-items-center rounded-sm outline-none hover:bg-muted hover:text-foreground"><X className="size-3" /></button>
  </span>
})

/** "+ Guide": pick a bin picture or drop one; it lands in the middle of the clip (move it by its time). */
function AddGuide({ rowId, count }: { rowId: string; count: number }) {
  const length = useScratchSelect((data) => rowOf(data, rowId)?.seconds ?? 8)
  const { place, placePictures } = useScratchActions()
  const [picking, setPicking] = useState(false)
  const at = Math.round(length * 5) / 10
  if (count >= GUIDES_MAX) return null
  return <PictureDropZone onDrop={(items) => void placePictures(rowId, items, 'guide', { at })} label="Guide" className="shrink-0">
    <BinMenu kinds={['picture']} title={`Pin a picture at ${seconds(at)}`} onPick={(item) => void place(rowId, item.id, 'guide', { at })} onImports={() => setPicking(true)}>
      <button type="button" data-scratch={R.guides(rowId)} title={`Pin a picture the clip passes through (up to ${GUIDES_MAX}). It lands at ${seconds(at)}; drop one here or pick from the bin.`}
        className={cn(CHIP, 'border-dashed outline-none hover:border-primary/60 hover:text-foreground')}><Plus className="size-3" />Guide</button>
    </BinMenu>
    <ImportPicker open={picking} onOpenChange={setPicking} onPick={(pictures) => { setPicking(false); void placePictures(rowId, pictures, 'guide', { at }) }} max={1} title="Pin a picture from imports" confirmLabel="Use as guide" />
  </PictureDropZone>
}

/** One reference picture: its face, `{{name}}` under it (a click puts it in the first shot's words, the pencil renames it), remove on hover. One carried from a row above (`from`) is faded and cannot be changed here. */
const RefPicture = memo(function RefPicture({ rowId, index, picture, from }: { rowId: string; index: number; picture: H3ReferencePicture; from?: number }) {
  const { key: mediaId, name, notes } = picture
  const item = useMedia(mediaId)
  const { sessionId, unplace, place, notify } = useScratchActions()
  const host = usePluginHost()
  const words = useWords()
  const { update, flush } = useWordsApi()
  const [renaming, setRenaming] = useState(false)
  const ready = item?.state === 'ready' ? item : null
  const tag = `{{${name}}}`
  const insert = () => {
    const first = words.shots[0]
    if (first && words.raw === null) {
      update({ shots: words.shots.map((shot, at) => at === 0 ? { ...shot, text: `${shot.text}${shot.text && !/\s$/.test(shot.text) ? ' ' : ''}${tag}` } : shot) })
      flush()
      notify(`${tag} added to the first shot`)
      return
    }
    void navigator.clipboard?.writeText(tag).then(() => notify(`${tag} copied`), () => undefined)
  }
  const rename = async (next: string) => {
    setRenaming(false)
    const clean = next.trim()
    if (!clean || clean === name) return
    if (await unplace(rowId, 'picture', index)) await place(rowId, mediaId, 'picture', { name: clean, notes, retention: picture.retention, index })
  }
  const carried = from !== undefined
  return <div className={cn('group/ref flex w-10 shrink-0 flex-col gap-0.5', carried && 'opacity-60')}
    title={carried ? `${tag} · from row ${from} (carried down; switch Carry off to leave them out here)` : `${tag}${notes ? `: ${notes}` : ''}`}>
    <div className="relative">
      <button type="button" data-bit-free disabled={!ready} aria-label={`Open ${name} large`} onClick={() => { if (ready) openPictureViewer(host, pictureOf(sessionId, ready, `Reference · ${name}`)) }}
        className="block w-full cursor-zoom-in rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-ring"><Face item={item} className="h-6 w-full" /></button>
      {carried ? null : <span className="absolute top-0.5 right-0.5 hidden gap-0.5 group-hover/ref:flex group-focus-within/ref:flex">
        <button type="button" aria-label={`Rename ${name}`} title="Rename" onClick={() => setRenaming(true)} className="grid size-4 place-items-center rounded-sm bg-black/70 text-white hover:bg-black"><Pencil className="size-2.5" /></button>
        <button type="button" aria-label={`Remove ${name}`} title={`Remove ${name}`} onClick={() => void unplace(rowId, 'picture', index)} className="grid size-4 place-items-center rounded-sm bg-black/70 text-white hover:bg-black"><X className="size-3" /></button>
      </span>}
    </div>
    {renaming && !carried
      ? <input autoFocus defaultValue={name} aria-label="Reference name" onFocus={(event) => event.currentTarget.select()} onBlur={(event) => void rename(event.currentTarget.value)}
        onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); else if (event.key === 'Escape') setRenaming(false) }}
        className="h-3.5 w-full min-w-0 rounded-sm border border-ring bg-background px-0.5 text-[10px] outline-none" />
      : <button type="button" data-bit-free onClick={insert} title={`${tag}: click to put it in the first shot's words${words.raw !== null ? ' (this row is written by hand: it is copied instead)' : ''}`}
        className="truncate rounded-sm text-center text-[10px] leading-3 text-muted-foreground outline-none hover:text-primary focus-visible:ring-1 focus-visible:ring-ring">{tag}</button>}
  </div>
})

/** The references block, 176×81: carried pictures (faded), the row's own up to 9 named pictures the words point at, a "+" that takes drops and the bin, and the count; more than two lines scroll inside. */
const ReferenceTray = memo(function ReferenceTray({ rowId }: { rowId: string }) {
  const pictures = useScratchSelect((data) => rowOf(data, rowId)?.media.pictures)
  const carried = useCarried(rowId).pictures
  const { place, placePictures } = useScratchActions()
  const [picking, setPicking] = useState(false)
  const count = pictures?.length ?? 0
  const empty = count + carried.length === 0
  const full = count >= PICTURES_MAX
  return <PictureDropZone onDrop={(items) => void placePictures(rowId, items.slice(0, PICTURES_MAX - count), 'picture')} disabled={full} label="Add as references" className="shrink-0">
    <div data-scratch={R.refs(rowId)} className="flex h-[81px] w-[176px] flex-wrap content-start gap-x-1 gap-y-0.5 overflow-x-hidden overflow-y-auto [scrollbar-width:thin]">
      {carried.map((picture, index) => <RefPicture key={`carried:${picture.key}:${index}`} rowId={rowId} index={index} picture={picture} from={picture.from} />)}
      {pictures?.map((picture, index) => <RefPicture key={`${picture.key}:${index}`} rowId={rowId} index={index} picture={picture} />)}
      {full ? null : <BinMenu kinds={['picture']} title="Add a reference picture" onPick={(item) => void place(rowId, item.id, 'picture')} onImports={() => setPicking(true)}>
        <button type="button" title={`Add reference pictures (${count} / ${PICTURES_MAX}): drop them here or pick from the bin. The words name each one as {{name}}.`}
          className={cn('flex shrink-0 flex-col items-center justify-center gap-0.5 rounded-sm border border-dashed border-border text-[10px] text-muted-foreground outline-none hover:border-primary/60 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring',
            empty ? 'h-[79px] w-full' : 'h-[38px] w-10')}>
          {empty
            ? <><ImagePlus className="size-5" /><span className="text-[11px]">Drop references</span></>
            : <><Plus className="size-3.5" /><span className="tabular-nums">{count} / {PICTURES_MAX}</span></>}
        </button>
      </BinMenu>}
    </div>
    <ImportPicker open={picking} onOpenChange={setPicking} onPick={(items) => { setPicking(false); void placePictures(rowId, items.slice(0, PICTURES_MAX - count), 'picture') }} max={PICTURES_MAX - count} title="Add reference pictures from imports" confirmLabel="Add as references" />
  </PictureDropZone>
})

/** A video or audio reference as a compact chip with remove. */
function ClipChip({ rowId, role, index, mediaId, detail }: { rowId: string; role: PlaceRole; index: number; mediaId: string; detail: string }) {
  const item = useMedia(mediaId)
  const { unplace } = useScratchActions()
  const Icon = role === 'video' ? Film : AudioLines
  return <span className={cn(CHIP, 'max-w-36 pr-0.5')} title={`${role === 'video' ? 'Video' : 'Audio'} reference: ${item?.label ?? 'missing'} (${detail})`}>
    <Icon className="size-3 shrink-0" /><span className="min-w-0 truncate">{item?.label ?? 'missing'}</span>
    <button type="button" aria-label={`Remove ${item?.label ?? 'this clip'}`} title="Remove" onClick={() => void unplace(rowId, role, index)} className="grid size-4 shrink-0 place-items-center rounded-sm outline-none hover:bg-muted hover:text-foreground"><X className="size-3" /></button>
  </span>
}

/** An audio clip carried from a row above: faded, not removable here. */
function CarriedAudioChip({ audio }: { audio: H3ReferenceAudio & { from: number } }) {
  const item = useMedia(audio.key)
  return <span className={cn(CHIP, 'max-w-36 opacity-60')} title={`Audio reference: ${item?.label ?? 'missing'}, from row ${audio.from} (carried down; switch Carry off to leave them out here)`}>
    <AudioLines className="size-3 shrink-0" /><span className="min-w-0 truncate">{item?.label ?? 'missing'}</span>
  </span>
}

/** "Carry refs" on a later row: it takes the reference pictures and audio clips of the row above (its own and what that one carried). */
function CarryRefs({ rowId }: { rowId: string }) {
  const stored = useScratchSelect((data) => rowOf(data, rowId)?.carryRefs ?? true)
  const { setRow } = useScratchActions()
  const [shown, hold] = useHeld(stored)
  const toggle = () => {
    const release = hold(!shown)
    void setRow(rowId, { carryRefs: !shown }).then((done) => { if (!done) release() })
  }
  return <button type="button" data-scratch={R.carryRefs(rowId)} aria-pressed={shown} onClick={toggle}
    title={shown ? "The reference pictures and audio of the row above carry down into this row. Click: leave them out here." : "This row uses only its own references. Click: carry the row above's down."}
    className={cn(CHIP, 'outline-none hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring', shown && 'bg-primary/15 text-foreground')}>Carry refs</button>
}

/** "+ Clip": a bin video or audio clip as a reference. */
function AddClip({ rowId, media }: { rowId: string; media: ScratchRowMedia }) {
  const { place } = useScratchActions()
  const videos = media.videos.length < 3
  const audios = media.audios.length < 3
  if (!videos && !audios) return null
  const kinds: MediaItem['kind'][] = [...videos ? ['video' as const] : [], ...audios ? ['audio' as const] : []]
  return <BinMenu kinds={kinds} title="Add a video or audio reference" onPick={(item) => void place(rowId, item.id, item.kind === 'video' ? 'video' : 'audio')}>
    <button type="button" title="Add a video (up to 3) or an audio clip (up to 3) from the bin as a reference" className={cn(CHIP, 'border-dashed outline-none hover:border-primary/60 hover:text-foreground')}><Plus className="size-3" />Clip</button>
  </BinMenu>
}

/** Chips under the media: guides, video and audio references (carried audio faded), carry refs, the audio cue, the control, and the row it continues. */
const InputChips = memo(function InputChips({ rowId, index }: { rowId: string; index: number }) {
  const carriedAudios = useCarried(rowId).audios
  const media = useScratchSelect((data) => rowOf(data, rowId)?.media)
  const length = useScratchSelect((data) => rowOf(data, rowId)?.seconds ?? 8)
  const aboveId = useScratchSelect((data) => data.session.rows[index - 1]?.id ?? null)
  const fresh = useScratchSelect((data) => rowOf(data, rowId)?.fresh === true)
  const { unplace } = useScratchActions()
  if (!media) return null
  const cue = media.audioAt
  return <div className="flex h-5 min-w-0 items-center gap-1 overflow-x-auto [scrollbar-width:none]">
    {media.guides.map((guide, at) => <GuideChip key={`${guide.key}:${at}`} rowId={rowId} index={at} mediaId={guide.key} at={guide.at} length={length} />)}
    <AddGuide rowId={rowId} count={media.guides.length} />
    {media.videos.map((video, at) => <ClipChip key={`${video.key}:${at}`} rowId={rowId} role="video" index={at} mediaId={video.key} detail={video.use} />)}
    {carriedAudios.map((audio, at) => <CarriedAudioChip key={`carried:${audio.key}:${at}`} audio={audio} />)}
    {media.audios.map((audio, at) => <ClipChip key={`${audio.key}:${at}`} rowId={rowId} role="audio" index={at} mediaId={audio.key} detail={audio.use} />)}
    <AddClip rowId={rowId} media={media} />
    {index > 0 && aboveId
      ? <>
        {fresh ? null : <button type="button" data-bit-free onClick={() => revealRow(aboveId)} title={`Continues row ${index}: its last frames open this row`} className={cn(CHIP, 'outline-none hover:text-foreground')}>↳ row {index}</button>}
        <CarryRefs rowId={rowId} />
      </>
      : null}
    {cue ? <CueChip rowId={rowId} cue={cue} length={length} onRemove={() => void unplace(rowId, 'audio_at')} /> : <AddCue rowId={rowId} />}
    {media.control
      ? <span className={cn(CHIP, 'pr-0.5')} title={`Control video steering the motion: ${media.control.type}`}><SlidersHorizontal className="size-3" />{media.control.type}
        <button type="button" aria-label="Remove the control" title="Remove the control" onClick={() => void unplace(rowId, 'control')} className="grid size-4 place-items-center rounded-sm outline-none hover:bg-muted hover:text-foreground"><X className="size-3" /></button>
      </span>
      : <AddControl rowId={rowId} />}
    {media.control ? <AddMask rowId={rowId} /> : null}
  </div>
})

/** The audio cue: its clip and the second it plays at (a click types another: it is placed again there). */
function CueChip({ rowId, cue, length, onRemove }: { rowId: string; cue: NonNullable<ScratchRowMedia['audioAt']>; length: number; onRemove: () => void }) {
  const item = useMedia(cue.key)
  const { place } = useScratchActions()
  const [typing, setTyping] = useState(false)
  return <span data-scratch={R.field(rowId, 'music')} className={cn(CHIP, 'max-w-44 pr-0.5')} title={`${item?.label ?? 'Audio'} plays at ${seconds(cue.at)}`}>
    <AudioLines className="size-3 shrink-0" />
    {typing
      ? <NumberBox autoFocus value={Number(cue.at.toFixed(2))} min={0} max={length} step={0.1} ariaLabel="Audio cue time in seconds"
        onCommit={(value) => { if (value !== cue.at) void place(rowId, cue.key, 'audio_at', { at: value }) }} onDone={() => setTyping(false)} className="w-14" />
      : <button type="button" onClick={() => setTyping(true)} title="Click to play it at another second" className="tabular-nums outline-none hover:text-foreground">{seconds(cue.at)}</button>}
    <span className="min-w-0 truncate">{item?.label ?? 'audio'}</span>
    <button type="button" aria-label="Remove the audio cue" title="Remove the audio cue" onClick={onRemove} className="grid size-4 shrink-0 place-items-center rounded-sm outline-none hover:bg-muted hover:text-foreground"><X className="size-3" /></button>
  </span>
}

const ADD = cn(CHIP, 'border-dashed outline-none hover:border-primary/60 hover:text-foreground')

/** "+ Audio cue": a bin audio clip that plays from second 0 (type another time on the chip). */
function AddCue({ rowId }: { rowId: string }) {
  const { place } = useScratchActions()
  return <BinMenu kinds={['audio']} title="Play an audio clip in this row" onPick={(item) => void place(rowId, item.id, 'audio_at', { at: 0 })}>
    <button type="button" title="Play an audio clip at a moment of this row (a set line, a soundtrack)" className={ADD}><Plus className="size-3" />Audio cue</button>
  </BinMenu>
}

/** "+ Control" with its type: a bin video that steers the motion. */
function AddControl({ rowId }: { rowId: string }) {
  const { place } = useScratchActions()
  const [type, setType] = useState<string>('pose')
  return <span className="inline-flex shrink-0 items-center gap-0.5">
    <select aria-label="Control type" title="What the control video gives H3" value={type} onChange={(event) => setType(event.target.value)}
      className="h-5 rounded-sm border border-border bg-transparent text-[11px] text-muted-foreground outline-none focus-visible:ring-1 focus-visible:ring-ring">
      {CONTROL_TYPES.map((name) => <option key={name} value={name}>{name}</option>)}
    </select>
    <BinMenu kinds={['video']} title={`Steer the motion with a ${type} video`} onPick={(item) => void place(rowId, item.id, 'control', { use: type })}>
      <button type="button" title="Steer the motion with a bin video (pose, depth, edges…)" className={ADD}><Plus className="size-3" />Control</button>
    </BinMenu>
  </span>
}

/** "+ Mask": shown once a control exists. */
function AddMask({ rowId }: { rowId: string }) {
  const { place } = useScratchActions()
  return <BinMenu kinds={['video']} title="Mask for the control video" onPick={(item) => void place(rowId, item.id, 'mask')}>
    <button type="button" title="A mask video for the control" className={ADD}><Plus className="size-3" />Mask</button>
  </BinMenu>
}

/**
 * What the row is made from, left of its take, all at once: the Start tile (row 1's first picture, or the end of the row above),
 * the End tile and the reference tray (carried references faded); under them the chips of the rest (guides, clips, cue, control).
 */
export const RowSource = memo(function RowSource({ rowId, index }: { rowId: string; index: number }) {
  return <div className="flex w-[472px] shrink-0 flex-col justify-center gap-1">
    <div className="flex gap-1"><StartTile rowId={rowId} index={index} /><EndTile rowId={rowId} /><ReferenceTray rowId={rowId} /></div>
    <InputChips rowId={rowId} index={index} />
  </div>
})

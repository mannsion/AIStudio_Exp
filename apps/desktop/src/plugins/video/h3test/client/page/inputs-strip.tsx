import { AudioLines, Expand, Film, ImagePlus, X } from 'lucide-react'
import { type DragEvent, type ReactNode, useCallback, useMemo, useRef, useState } from 'react'
import { usePictureDrop } from '~/components/pictures/drag'
import { PicturePicker, type PicturePlace } from '~/components/pictures/picture-picker'
import { pictureUrl } from '~/lib/pictures/api'
import { mediaPictureRef } from '~/plugins/video/scratch/contracts/storage'
import { NumberBox } from '~/components/ui/number-input'
import type { DraggedPicture } from '~/lib/pictures/types'
import { cn } from '~/lib/utils'
import { scratchMediaSrc } from '~/plugins/video/scratch/client/api'
import { scratchCalls } from '~/plugins/video/scratch/client/calls'
import { usePluginHost } from '~/lib/plugins/host/context'
import { openPictureViewer } from '~/plugins/video/scratch/client/rows/picture-viewer'
import { pictureOf } from '~/plugins/video/scratch/client/rows/row-source'
import { openTakeViewer } from '~/plugins/video/scratch/client/takes/take-viewer'
import { rowOf, useScratchActions, useScratchSelect } from '~/plugins/video/scratch/client/state/scratch-context'
import type { PlaceRole } from '~/plugins/video/scratch/contracts/targets'
import type { MediaItem } from '~/plugins/video/scratch/contracts/types'
import type { PlaceOptions } from '~/plugins/video/scratch/domain/place'
import { activeOutput } from '~/plugins/video/scratch/domain/rows'
import { errorMessage } from '~/lib/format'

type Kind = 'picture' | 'video' | 'audio'
const ACCEPT: Record<Kind, string> = { picture: 'image/*', video: 'video/*', audio: 'audio/*' }
const MAX = { pictures: 9, videos: 3, audios: 3, guides: 8 }
const CONTROL_TYPES = ['pose', 'depth', 'canny', 'hed', 'mlsd', 'scribble', 'layout', 'gray'] as const
/** What H3 does with a reference video (its prompt names each by its use). */
const VIDEO_USES = [
  { id: 'reference', label: 'Look', line: 'A reference for how it looks' }, { id: 'structure', label: 'Motion', line: 'The clip follows its motion and structure' },
  { id: 'continue', label: 'Continue', line: 'The clip carries on from it' }, { id: 'edit', label: 'Edit', line: 'The source video to edit' },
] as const
/** What H3 does with a reference audio clip. */
const AUDIO_USES = [{ id: 'voice', label: 'Voice', line: 'A voice to speak in' }, { id: 'music', label: 'Music', line: 'Music to play' }, { id: 'copy', label: 'Copy', line: 'Sound copied as it is' }] as const
/** Every slot is the same size: one even strip. */
const SLOT = 'relative h-24 w-36 shrink-0 overflow-hidden rounded-md'
const TAG = 'pointer-events-none absolute top-1 left-1 rounded bg-black/65 px-1.5 text-[11px] leading-5 font-medium text-white'

const hasFiles = (event: DragEvent) => Array.from(event.dataTransfer.types).includes('Files')

/** A drop place for desktop files (uploaded to the test) and, for pictures, pictures dragged in the app; a click opens the file picker. */
function useDrop(kind: Kind, onFiles: (files: File[]) => void, onPictures?: (items: DraggedPicture[]) => void) {
  const pictures = usePictureDrop({ onDrop: (items) => onPictures?.(items), disabled: !onPictures })
  const [fileOver, setFileOver] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const take = (files: File[]) => { const fit = files.filter((file) => file.type.startsWith(`${kind === 'picture' ? 'image' : kind}/`)); if (fit.length) onFiles(fit) }
  const props = {
    onDragEnter: (event: DragEvent<HTMLElement>) => { if (hasFiles(event)) { event.preventDefault(); setFileOver(true) } else pictures.props.onDragEnter(event) },
    onDragOver: (event: DragEvent<HTMLElement>) => { if (hasFiles(event)) { event.preventDefault(); event.dataTransfer.dropEffect = 'copy' } else pictures.props.onDragOver(event) },
    onDragLeave: (event: DragEvent<HTMLElement>) => {
      if (!hasFiles(event)) { pictures.props.onDragLeave(event); return }
      if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setFileOver(false)
    },
    onDrop: (event: DragEvent<HTMLElement>) => { if (hasFiles(event)) { event.preventDefault(); setFileOver(false); take(Array.from(event.dataTransfer.files)) } else pictures.props.onDrop(event) },
  }
  const picker = <input ref={input} type="file" accept={ACCEPT[kind]} multiple hidden onChange={(event) => { take(Array.from(event.target.files ?? [])); event.target.value = '' }} />
  return { over: fileOver || pictures.over, props, browse: () => input.current?.click(), picker }
}

/** Files uploaded then placed in `role`; app pictures placed straight away. */
function usePlacing(rowId: string) {
  const { sessionId, place, placePictures, run } = useScratchActions()
  const files = useCallback(async (list: File[], role: PlaceRole, options?: PlaceOptions, limit = list.length) => {
    const made = await run(() => scratchCalls.upload(sessionId, list.slice(0, Math.max(0, limit))))
    for (const item of made ?? []) await place(rowId, item.id, role, options)
  }, [sessionId, place, run, rowId])
  const pictures = useCallback((items: DraggedPicture[], role: PlaceRole, options?: PlaceOptions) => void placePictures(rowId, items, role, options), [placePictures, rowId])
  return { files, pictures }
}

const useMediaItem = (id: string | null | undefined): MediaItem | undefined => useScratchSelect((data) => id ? data.media.get(id) : undefined)

/** A placed item: its picture (or a video's poster, an audio's mark), its tag, remove, and whatever goes under it. */
function Filled({ id, tag, onRemove, children }: { id: string; tag: string; onRemove: () => void; children?: ReactNode }) {
  const { sessionId } = useScratchActions()
  const host = usePluginHost()
  const item = useMediaItem(id)
  // the whole picture shows (never cropped); the middle button opens it large
  const open = item?.state === 'ready' && item.kind !== 'audio'
    ? () => item.kind === 'video' ? openTakeViewer(host, { kind: 'stitch', sessionId, mediaId: item.id }) : openPictureViewer(host, pictureOf(sessionId, item, tag))
    : null
  return <div className={cn(SLOT, 'group border border-border bg-black')} title={item?.label}>
    {item?.kind === 'audio'
      ? <div className="grid size-full place-items-center bg-muted"><AudioLines className="size-7 text-muted-foreground" /></div>
      : item?.state === 'ready' ? <img src={scratchMediaSrc(sessionId, id, { thumb: true })} alt={item.label} draggable={false} className="size-full object-contain" /> : null}
    {open ? <button type="button" aria-label={`Open ${tag} large`} title="Open it large" onClick={open}
      className="absolute top-1/2 left-1/2 hidden size-8 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-black/65 text-white group-hover:grid hover:bg-black"><Expand className="size-4" /></button> : null}
    <span className={TAG}>{tag}</span>
    <button type="button" aria-label={`Remove: ${tag}`} onClick={onRemove} className="absolute top-1 right-1 hidden size-6 place-items-center rounded bg-black/70 text-white group-hover:grid hover:bg-black"><X className="size-3.5" /></button>
    {children ? <div className="absolute inset-x-0 bottom-0 bg-black/70 px-1.5 py-0.5 text-[11px] text-white">{children}</div> : null}
  </div>
}

/** An empty slot: drop on it or click it (a picture slot opens the app's pictures: pictures come in through Image › Import). */
function Empty({ kind, label, onFiles, onPictures }: { kind: Kind; label: string; onFiles: (files: File[]) => void; onPictures?: (items: DraggedPicture[]) => void }) {
  const drop = useDrop(kind, onFiles, onPictures)
  const [picking, setPicking] = useState(false)
  const Icon = kind === 'picture' ? ImagePlus : kind === 'video' ? Film : AudioLines
  const choose = kind === 'picture' && onPictures ? () => setPicking(true) : drop.browse
  return <div {...drop.props} className={SLOT}>
    {picking && onPictures ? <TestPicturePicker onClose={() => setPicking(false)} onPick={onPictures} /> : null}
    <button type="button" onClick={choose} className={cn('flex size-full flex-col items-center justify-center gap-1 rounded-md border border-dashed text-xs', drop.over ? 'border-primary bg-primary/10 text-primary' : 'border-border text-muted-foreground hover:border-primary/50 hover:text-foreground')}>
      <Icon className="size-5" />{label}
    </button>
    {drop.picker}
  </div>
}

/** Start or end picture: one slot. */
function Frame({ rowId, role, label }: { rowId: string; role: 'first' | 'last'; label: string }) {
  const key = useScratchSelect((data) => { const row = rowOf(data, rowId); return role === 'first' ? row?.first ?? null : row?.media.last ?? null })
  const { unplace } = useScratchActions()
  const placing = usePlacing(rowId)
  if (key) return <Filled id={key} tag={label} onRemove={() => void unplace(rowId, role)} />
  return <Empty kind="picture" label={label} onFiles={(files) => void placing.files(files, role, undefined, 1)} onPictures={(items) => placing.pictures(items.slice(0, 1), role)} />
}

/** A reference picture with its name, the one the prompt calls it by; click the name to change it. */
function Reference({ rowId, index }: { rowId: string; index: number }) {
  const picture = useScratchSelect((data) => rowOf(data, rowId)?.media.pictures[index])
  const { place, unplace, read, setError } = useScratchActions()
  const [renaming, setRenaming] = useState(false)
  if (!picture) return null
  const rename = async (name: string) => {
    setRenaming(false)
    const next = name.trim()
    if (!next || next === picture.name) return
    // a name another reference has is refused before anything moves (a refused place would leave the picture out)
    const taken = (rowOf(read(), rowId)?.media.pictures ?? []).some((other, at) => at !== index && other.name.trim().toLowerCase() === next.toLowerCase())
    if (taken) { setError(`Another reference is already called "${next}": every reference has its own name.`); return }
    const was = { name: picture.name, notes: picture.notes, retention: picture.retention, index }
    if (!await unplace(rowId, 'picture', index)) return
    if (!await place(rowId, picture.key, 'picture', { name: next, notes: picture.notes, retention: picture.retention, index })) await place(rowId, picture.key, 'picture', was)
  }
  return <Filled id={picture.key} tag={`Ref ${index + 1}`} onRemove={() => void unplace(rowId, 'picture', index)}>
    {renaming
      ? <input autoFocus defaultValue={picture.name} aria-label="Reference name" onBlur={(event) => void rename(event.currentTarget.value)}
        onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); if (event.key === 'Escape') setRenaming(false) }}
        className="h-5 w-full rounded-sm bg-background px-1 text-[11px] text-foreground outline-none" />
      : <button type="button" onClick={() => setRenaming(true)} title="Rename" className="block w-full truncate text-left hover:underline">{picture.name}</button>}
  </Filled>
}

/**
 * What goes into the video, all optional, in one even strip: Start, End, the reference pictures (named as the prompt calls them),
 * then reference videos and audio, guide pictures, the audio cue and the control video, and "More" to add those. Desktop files
 * and app pictures drop on any slot; a click opens the file picker.
 */
export function InputsStrip({ rowId }: { rowId: string }) {
  const media = useScratchSelect((data) => rowOf(data, rowId)?.media)
  const seconds = useScratchSelect((data) => rowOf(data, rowId)?.seconds ?? 8)
  const { unplace, place, retimeGuide } = useScratchActions()
  const placing = usePlacing(rowId)
  const [control, setControl] = useState<(typeof CONTROL_TYPES)[number]>('pose')
  const [videoUse, setVideoUse] = useState<(typeof VIDEO_USES)[number]['id']>('reference')
  const [audioUse, setAudioUse] = useState<(typeof AUDIO_USES)[number]['id']>('voice')
  if (!media) return null
  // a placed video's or audio's use, changed in place (taken out and put back with the new use)
  const reuseVideo = async (index: number, use: string) => { const video = media.videos[index]; if (video && video.use !== use && await unplace(rowId, 'video', index)) await place(rowId, video.key, 'video', { use, audio: video.audio, index }) }
  const reuseAudio = async (index: number, use: string) => { const audio = media.audios[index]; if (audio && audio.use !== use && await unplace(rowId, 'audio', index)) await place(rowId, audio.key, 'audio', { use, speaker: audio.speaker, index }) }
  const useSelect = <T extends string>(label: string, value: T, list: readonly { id: T; label: string; line: string }[], onChange: (next: T) => void) =>
    <select aria-label={label} value={value} onChange={(event) => onChange(event.target.value as T)} className="h-5 max-w-full rounded-sm bg-black/40 px-0.5 text-[11px] text-white outline-none">
      {list.map((one) => <option key={one.id} value={one.id} title={one.line}>{one.label}</option>)}
    </select>
  const room = { pictures: MAX.pictures - media.pictures.length, videos: MAX.videos - media.videos.length, audios: MAX.audios - media.audios.length, guides: MAX.guides - media.guides.length }
  const at = Math.round(seconds * 5) / 10
  const group = (title: string, line: string, slots: ReactNode) => <div className="space-y-1.5">
    <h3 className="text-sm"><span className="font-medium">{title}</span> <span className="text-muted-foreground">· {line}</span></h3>
    <div className="flex flex-wrap gap-2">{slots}</div>
  </div>
  return <section className="space-y-4">
    <h2 className="text-sm font-semibold">Inputs <span className="font-normal text-muted-foreground">· everything MiniMax H3 takes, all optional · drop files or pictures on a slot, or click it</span></h2>
    {group('Frames', 'the exact first and last picture (with references they are pinned instead)', <>
      <Frame rowId={rowId} role="first" label="Start" />
      <Frame rowId={rowId} role="last" label="End" />
    </>)}
    {group('Reference pictures', `a subject the video keeps looking the same (a person, a thing, a place), named as the prompt calls it (up to ${MAX.pictures})`, <>
      {media.pictures.map((picture, index) => <Reference key={`${picture.key}:${index}`} rowId={rowId} index={index} />)}
      {room.pictures > 0 ? <Empty kind="picture" label="Reference picture" onFiles={(files) => void placing.files(files, 'picture', undefined, room.pictures)} onPictures={(items) => placing.pictures(items.slice(0, room.pictures), 'picture')} /> : null}
    </>)}
    {group('Reference videos', `not a subject: a clip the video follows, by use (Look, Motion, Continue, Edit), 2–15 s each (up to ${MAX.videos})`, <>
      {media.videos.map((video, index) => <Filled key={`${video.key}:${index}`} id={video.key} tag={`Video ${index + 1}`} onRemove={() => void unplace(rowId, 'video', index)}>
        {useSelect('What the video is for', video.use, VIDEO_USES, (next) => void reuseVideo(index, next))}
      </Filled>)}
      {room.videos > 0 ? <>
        <Empty kind="video" label={`Video · ${VIDEO_USES.find((one) => one.id === videoUse)!.label}`} onFiles={(files) => void placing.files(files, 'video', { use: videoUse }, room.videos)} />
        <select aria-label="What a new video is for" value={videoUse} onChange={(event) => setVideoUse(event.target.value as typeof videoUse)} className="h-8 self-end rounded-md border border-input bg-background px-2 text-sm">
          {VIDEO_USES.map((one) => <option key={one.id} value={one.id}>{one.label} · {one.line}</option>)}
        </select>
        <FromVideo rowId={rowId} />
      </> : null}
    </>)}
    {group('Reference audio', `a clip the sound follows, by use (Voice, Music, Copy) (up to ${MAX.audios})`, <>
      {media.audios.map((audio, index) => <Filled key={`${audio.key}:${index}`} id={audio.key} tag={`Audio ${index + 1}`} onRemove={() => void unplace(rowId, 'audio', index)}>
        {useSelect('What the audio is for', audio.use, AUDIO_USES, (next) => void reuseAudio(index, next))}
      </Filled>)}
      {room.audios > 0 ? <>
        <Empty kind="audio" label={`Audio · ${AUDIO_USES.find((one) => one.id === audioUse)!.label}`} onFiles={(files) => void placing.files(files, 'audio', { use: audioUse }, room.audios)} />
        <select aria-label="What a new audio clip is for" value={audioUse} onChange={(event) => setAudioUse(event.target.value as typeof audioUse)} className="h-8 self-end rounded-md border border-input bg-background px-2 text-sm">
          {AUDIO_USES.map((one) => <option key={one.id} value={one.id}>{one.label} · {one.line}</option>)}
        </select>
      </> : null}
    </>)}
    {group('Guide pictures', `pictures the video passes through, each at a second (up to ${MAX.guides})`, <>
      {media.guides.map((guide, index) => <Filled key={`${guide.key}:${index}`} id={guide.key} tag="Guide" onRemove={() => void unplace(rowId, 'guide', index)}>
        <span className="flex items-center gap-1">at<NumberBox ariaLabel="Second it shows at" value={guide.at} min={0} max={seconds} step={0.1} className="h-5 w-14 text-[11px]" onCommit={(value) => void retimeGuide(rowId, index, value)} />s</span>
      </Filled>)}
      {room.guides > 0 ? <Empty kind="picture" label={`Guide at ${at} s`} onFiles={(files) => void placing.files(files, 'guide', { at }, room.guides)} onPictures={(items) => placing.pictures(items.slice(0, room.guides), 'guide', { at })} /> : null}
    </>)}
    {group('Audio cue', 'a sound clip that plays from a second (a line, a song)', media.audioAt
      ? <Filled id={media.audioAt.key} tag="Cue" onRemove={() => void unplace(rowId, 'audio_at')}>
        <span className="flex items-center gap-1">from<NumberBox ariaLabel="Second it plays from" value={media.audioAt.at} min={0} max={seconds} step={0.1} className="h-5 w-14 text-[11px]" onCommit={(value) => void place(rowId, media.audioAt!.key, 'audio_at', { at: value })} />s</span>
      </Filled>
      : <Empty kind="audio" label="Audio cue" onFiles={(files) => void placing.files(files, 'audio_at', { at: 0 }, 1)} />)}
    {group('Control video', 'steers the motion: pose, depth, edges, a layout', media.control?.source.kind === 'video'
      ? <Filled id={media.control.source.key} tag={`Control · ${media.control.type}`} onRemove={() => void unplace(rowId, 'control')} />
      : <>
        <Empty kind="video" label={`${control} video`} onFiles={(files) => void placing.files(files, 'control', { use: control }, 1)} />
        <select aria-label="Control type" value={control} onChange={(event) => setControl(event.target.value as typeof control)} className="h-8 self-end rounded-md border border-input bg-background px-2 text-sm">{CONTROL_TYPES.map((one) => <option key={one}>{one}</option>)}</select>
      </>)}
  </section>
}

/** Another video's active output as this video's Look reference (its last 5 s): how the next video keeps the colour and light. */
function FromVideo({ rowId }: { rowId: string }) {
  const { sessionId, notify, setError } = useScratchActions()
  const others = useScratchSelect((data) => data.session.rows.flatMap((row, index) => {
    if (row.id === rowId) return []
    const output = activeOutput(row, data.takes)
    return output ? [{ number: index + 1, takeId: output.id }] : []
  }), (a, b) => JSON.stringify(a) === JSON.stringify(b))
  if (!others.length) return null
  return <select aria-label="Use another video's output as a Look reference" value="" className="h-8 self-end rounded-md border border-input bg-background px-2 text-sm"
    onChange={(event) => {
      const takeId = event.target.value
      if (!takeId) return
      notify('Cutting it as a Look reference…')
      void scratchCalls.takeAsReference(sessionId, rowId, takeId).then(() => notify('Look reference placed'), (error) => setError(errorMessage(error)))
    }}>
    <option value="">Look of another video…</option>
    {others.map((one) => <option key={one.takeId} value={one.takeId}>Video {one.number}'s active output</option>)}
  </select>
}

/** The app's pictures for a picture slot: this test's bin, the imports and the Scratchpad (one picked, placed at once). */
function TestPicturePicker({ onClose, onPick }: { onClose: () => void; onPick: (items: DraggedPicture[]) => void }) {
  const { sessionId } = useScratchActions()
  const bin = useScratchSelect((data) => [...data.media.values()].filter((item) => item.kind === 'picture' && item.state === 'ready' && item.file?.ext === 'png').map((item) => ({ id: item.id, label: item.label })),
    (a, b) => JSON.stringify(a) === JSON.stringify(b))
  const places = useMemo<PicturePlace[]>(() => [{
    key: 'test', label: 'This test',
    pictures: bin.map((item) => { const ref = mediaPictureRef(sessionId, item.id); return { ref, label: item.label, src: pictureUrl(ref, 256) } }),
  }], [bin, sessionId])
  return <PicturePicker open onOpenChange={(open) => { if (!open) onClose() }} max={1} title="Pick a picture" confirmLabel="Use it" places={places} scratchpad="picture"
    onPick={(items) => { onClose(); onPick(items) }} />
}

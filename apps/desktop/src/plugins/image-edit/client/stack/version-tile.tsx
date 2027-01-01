import { CornerDownRight, Download, Eye, FileX2, LoaderCircle, RotateCcw, Scissors, Square, Star, Trash2, Crown, Replace, ImageUp } from 'lucide-react'
import { memo, type ReactNode } from 'react'
import { startPictureDrag } from '~/components/pictures/drag'
import { Button } from '~/components/ui/button'
import { Progress } from '~/components/ui/progress'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { TileTitle } from '~/components/gallery/tile-title'
import { TILE_BAR } from '~/lib/gallery/window'
import type { ImageJob } from '~/lib/image-runs/types'
import { cn } from '~/lib/utils'
import type { EditVersion } from '~/plugins/image-edit/contracts/types'
import { editImageUrl } from '~/plugins/image-edit/client/api'
import { editVersionDrag } from '~/plugins/image-edit/contracts/picture'

/** What a version's buttons do (the stack panel wires them to the server functions). */
export type VersionActionHandlers = {
  pick(version: EditVersion): void
  makeOriginal(version: EditVersion, replace: boolean): void
  useAsStart(version: EditVersion): void
  split(version: EditVersion): void
  discard(version: EditVersion): void
  view(version: EditVersion): void
  retry(version: EditVersion): void
  stop(version: EditVersion): void
  /** Send to Detail: whether the Image plugin's capability is there, and opens its popup for this version. */
  canSendToDetail(): boolean
  sendToDetail(version: EditVersion): void
}

export const isWorking = (version: EditVersion) => version.status === 'queued' || version.status === 'running'

/** A version's size as text. */
export const sizeText = (version: EditVersion) => version.image ? `${version.image.width}×${version.image.height}` : ''

const OPERATION: Record<EditVersion['operation'], string> = { original: 'Original', edit: 'Edit', fill: 'Fill', resize: 'Resize', enhance: 'Enhance' }
export const operationText = (version: EditVersion) => OPERATION[version.operation]

/** A hue from a batch id, so the versions one request made share a quiet colour. */
export function batchColor(batch: string | null): string | undefined {
  if (!batch) return undefined
  let hash = 0
  for (let index = 0; index < batch.length; index++) hash = (hash * 31 + batch.charCodeAt(index)) % 360
  return `hsl(${hash} 55% 55%)`
}

/** The file name a downloaded version gets: the stack's name and the picture's size. */
export const downloadName = (stackName: string, version: EditVersion) =>
  `${stackName.replace(/[\\/:*?"<>|]+/g, ' ').trim() || 'image'}${version.image ? ` ${version.image.width}x${version.image.height}` : ''}.png`

/** Saves a version's picture as a file. */
function downloadVersion(boardId: string, stackId: string, stackName: string, version: EditVersion) {
  const link = document.createElement('a')
  link.href = editImageUrl(boardId, stackId, version.id)
  link.download = downloadName(stackName, version)
  link.click()
}

/** The right-click menu of a version: what its buttons do, in words, the same rules (an improved version is an output). */
export function versionMenu({ boardId, stackId, stackName, version, isOriginal, isPick, handlers }: {
  boardId: string; stackId: string; stackName: string; version: EditVersion; isOriginal: boolean; isPick: boolean; handlers: VersionActionHandlers
}): ContextMenuItem[] {
  const done = version.status === 'complete'
  const history = !version.improved
  const items: ContextMenuItem[] = []
  if (done) items.push({ label: 'View large', icon: Eye, onSelect: () => handlers.view(version) })
  if (done && history) items.push({ label: 'Edit from this version', icon: CornerDownRight, onSelect: () => handlers.useAsStart(version) })
  if (isWorking(version)) items.push({ label: 'Stop', icon: Square, onSelect: () => handlers.stop(version) })
  if (version.status === 'failed' || version.status === 'cancelled') items.push({ label: 'Retry', icon: RotateCcw, onSelect: () => handlers.retry(version) })
  if (done && (history || !isOriginal)) items.push(null)
  if (done && history) items.push({ label: isPick ? 'Picked' : 'Pick (show it in the gallery)', icon: Star, disabled: isPick, onSelect: () => handlers.pick(version) })
  if (done && !isOriginal) {
    items.push({ label: 'Make it the original', icon: Crown, onSelect: () => handlers.makeOriginal(version, false) })
    items.push({ label: 'Make it the original, delete the old one', icon: Replace, onSelect: () => handlers.makeOriginal(version, true) })
  }
  if (done && history && !isOriginal) items.push({ label: 'Split out into its own picture', icon: Scissors, onSelect: () => handlers.split(version) })
  if (done && handlers.canSendToDetail()) items.push(null, { label: 'Send to Detail…', icon: ImageUp, onSelect: () => handlers.sendToDetail(version) })
  if (done) items.push(null, { label: 'Download', icon: Download, onSelect: () => downloadVersion(boardId, stackId, stackName, version) })
  if (!isOriginal) items.push(null, { label: 'Discard', icon: Trash2, destructive: true, onSelect: () => handlers.discard(version) })
  return items
}

/**
 * The buttons a version offers; `compact` for the tile (icons over its picture), else labelled for the large view. An
 * improved version is an output: it can be viewed, downloaded, made the original or discarded, never picked, edited or split.
 */
export function VersionActions({ boardId, stackId, stackName, version, isOriginal, isPick, handlers, compact = true }: {
  boardId: string
  stackId: string
  stackName: string
  version: EditVersion
  isOriginal: boolean
  isPick: boolean
  handlers: VersionActionHandlers
  compact?: boolean
}) {
  const done = version.status === 'complete'
  const history = !version.improved
  const download = () => compact
    ? <a key="Download" href={editImageUrl(boardId, stackId, version.id)} download={downloadName(stackName, version)} aria-label="Download" title="Download" onClick={(event) => event.stopPropagation()}
        className="inline-flex size-6 items-center justify-center rounded-md bg-background/90 text-secondary-foreground shadow hover:bg-accent"><Download className="size-3.5" /></a>
    : <Button key="Download" size="sm" variant="outline" asChild><a href={editImageUrl(boardId, stackId, version.id)} download={downloadName(stackName, version)}><Download className="size-3.5" />Download</a></Button>
  const button = (label: string, icon: ReactNode, run: () => void, options: { disabled?: boolean; active?: boolean; danger?: boolean } = {}) =>
    compact
      ? <Button key={label} size="icon-sm" variant="secondary" aria-label={label} title={label} disabled={options.disabled} onClick={(event) => { event.stopPropagation(); run() }}
          className={cn('size-6 bg-background/90 shadow', options.active && 'text-amber-500', options.danger && 'text-destructive')}>{icon}</Button>
      : <Button key={label} size="sm" variant="outline" disabled={options.disabled} onClick={run} className={cn(options.danger && 'text-destructive')}>{icon}{label}</Button>
  return <>
    {isWorking(version) ? button('Stop', <Square className="size-3 fill-current" />, () => handlers.stop(version)) : null}
    {version.status === 'failed' || version.status === 'cancelled' ? button('Retry', <RotateCcw className="size-3.5" />, () => handlers.retry(version)) : null}
    {done && history ? button(isPick ? 'Picked' : 'Pick', <Star className={cn('size-3.5', isPick && 'fill-current')} />, () => handlers.pick(version), { disabled: isPick, active: isPick }) : null}
    {done && !isOriginal ? button(history ? 'Make original' : 'Make it the original', <Crown className="size-3.5" />, () => handlers.makeOriginal(version, false)) : null}
    {done && !isOriginal ? button('Make original and delete the old one', <Replace className="size-3.5" />, () => handlers.makeOriginal(version, true)) : null}
    {done && history ? button('Use as start', <CornerDownRight className="size-3.5" />, () => handlers.useAsStart(version)) : null}
    {done && history && !isOriginal ? button('Split out', <Scissors className="size-3.5" />, () => handlers.split(version)) : null}
    {done && handlers.canSendToDetail() ? button('Send to Detail…', <ImageUp className="size-3.5" />, () => handlers.sendToDetail(version)) : null}
    {done ? button('View large', <Eye className="size-3.5" />, () => handlers.view(version)) : null}
    {done ? download() : null}
    {!isOriginal ? button('Discard', <Trash2 className="size-3.5" />, () => handlers.discard(version), { danger: true }) : null}
  </>
}

type TileProps = {
  boardId: string
  stackId: string
  version: EditVersion
  /** The thumbnail's size, px. */
  thumb: number
  isOriginal: boolean
  isPick: boolean
  isStart: boolean
  /** The live run of this version while it runs. */
  job: ImageJob | null
  handlers: VersionActionHandlers
  label: string
  stackName: string
  onOpen(version: EditVersion): void
}

/** One version: its picture in a square, status and marks over it, its buttons over the top right while open, its label below. */
export const VersionTile = memo(function VersionTile({ boardId, stackId, version, thumb, isOriginal, isPick, isStart, job, handlers, label, stackName, onOpen }: TileProps) {
  const fraction = job?.progress && job.progress.max > 0 ? Math.min(1, job.progress.value / job.progress.max) : null
  const color = batchColor(version.batch)
  return <ContextMenu items={versionMenu({ boardId, stackId, stackName, version, isOriginal, isPick, handlers })}><div
    data-version={version.id}
    className={cn(
      'gallery-tile relative flex min-w-0 flex-col overflow-hidden rounded-lg border border-border bg-card shadow-xs transition-shadow hover:shadow-md',
      isStart && 'outline-2 outline-offset-1 outline-primary',
    )}
    style={color ? { borderTopColor: color, borderTopWidth: 3 } : undefined}
  >
    <button
      type="button"
      draggable={version.status === 'complete'}
      aria-label={label}
      onDragStart={(event) => startPictureDrag(event, [editVersionDrag({ boardId, stackId, versionId: version.id, label, thumbnailUrl: editImageUrl(boardId, stackId, version.id, thumb) })])}
      onClick={() => onOpen(version)}
      className="relative block aspect-square w-full cursor-pointer bg-muted/50 outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
    >
      {version.status === 'complete'
        ? <img
            src={editImageUrl(boardId, stackId, version.id, thumb)}
            alt=""
            draggable={false}
            decoding="async"
            ref={(element) => { if (element?.complete && element.naturalWidth) element.dataset.loaded = 'true' }}
            onLoad={(event) => { event.currentTarget.dataset.loaded = 'true' }}
            className="pointer-events-none absolute inset-0 size-full object-contain opacity-0 transition-opacity duration-150 data-[loaded=true]:opacity-100"
          />
        : null}
      {version.status === 'queued' || version.status === 'running'
        ? <span className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 p-2 text-center text-small text-muted-foreground">
            <LoaderCircle className={cn('size-5', version.status === 'running' && 'animate-spin')} />
            <span>{version.status === 'queued' ? 'Waiting' : job?.stage ?? 'Running'}</span>
            {version.status === 'running'
              ? <Progress fraction={fraction} size="sm" className="w-3/4" />
              : null}
          </span>
        : null}
      {version.status === 'failed' || version.status === 'cancelled'
        ? <span className="absolute inset-0 flex flex-col items-center justify-center gap-1 overflow-hidden p-2 text-center text-small text-destructive">
            <FileX2 className="size-5" />
            <span>{version.status === 'cancelled' ? 'Stopped' : 'Failed'}</span>
            {version.error ? <span className="line-clamp-4 break-words text-[11px] text-muted-foreground" title={version.error}>{version.error}</span> : null}
          </span>
        : null}
    </button>
    <div className="pointer-events-none absolute top-1.5 left-1.5 flex items-center gap-1">
      {version.improved ? <span className="rounded bg-amber-500 px-1.5 py-0.5 text-[10px] font-medium text-white shadow">Improved</span> : null}
      {isOriginal ? <span className="rounded bg-primary px-1.5 py-0.5 text-[10px] font-medium text-primary-foreground shadow">Original</span> : null}
      {isPick && !version.improved ? <Star className="size-4 fill-amber-400 text-amber-500 drop-shadow" aria-label="Picked" /> : null}
    </div>
    <div className="tile-reveal absolute top-1.5 right-1.5 flex max-w-[calc(100%-3rem)] flex-wrap items-center justify-end gap-0.5">
      <VersionActions boardId={boardId} stackId={stackId} stackName={stackName} version={version} isOriginal={isOriginal} isPick={isPick} handlers={handlers} />
    </div>
    <div className="flex shrink-0 items-center gap-1.5 border-t border-border/70 px-2 text-[12px] leading-none" style={{ height: TILE_BAR }}>
      <TileTitle text={label} />
    </div>
  </div></ContextMenu>
})

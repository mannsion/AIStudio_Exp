import { AudioLines, Film, ImagePlus, Maximize2, Replace, X } from 'lucide-react'
import { type DragEvent, memo, useMemo, useRef, useState } from 'react'
import { usePictureDrop } from '~/components/pictures/drag'
import { ActionMenu } from '~/components/ui/action-menu'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { isFileDrag } from '~/lib/pictures/drag'
import { isWebDrag, webDropFiles } from '~/lib/pictures/web-drop'
import { cn } from '~/lib/utils'
import { VIDEO_ITEMS_MIME, type DraggedItems, type RoleSlotProps, type TimelineDrop } from './types'

type Kind = RoleSlotProps['accepts'][number]
const WORD = { image: 'picture', video: 'clip', audio: 'sound' } as const
const ICON = { image: ImagePlus, video: Film, audio: AudioLines } as const

/** The pool items a drag carries (`{ session, ids }` under the items MIME), or null for anything that does not read as that. */
function readItems(raw: string): DraggedItems | null {
  try {
    const value = JSON.parse(raw) as Partial<DraggedItems>
    return typeof value.session === 'string' && Array.isArray(value.ids) && value.ids.every((id) => typeof id === 'string') ? { session: value.session, ids: value.ids } : null
  } catch {
    return null
  }
}

const carriesItems = (event: DragEvent) => event.dataTransfer.types.includes(VIDEO_ITEMS_MIME)

/** A file type (MIME) one of `accepts` takes, or a type the browser does not say (the owner checks the file). */
const fits = (type: string, accepts: readonly Kind[]) => !accepts.length || !type || accepts.some((kind) => type.startsWith(`${kind}/`))

/** Whether the files a drag carries include one the slot takes (their types are readable while the drag is over). */
function filesFit(transfer: DataTransfer, accepts: readonly Kind[]): boolean {
  const types = Array.from(transfer.items ?? []).filter((item) => item.kind === 'file').map((item) => item.type)
  // a file the browser gives no type yet (often one dragged from another browser) may be a picture
  return !types.length || types.some((type) => fits(type, accepts) || (type === '' && accepts.includes('image')))
}

/**
 * Makes an element take what the video pages drag: pool items (`{ session, ids }` under `VIDEO_ITEMS_MIME`, reported as `{ kind: 'items' }`)
 * and the app's pictures (`{ kind: 'pictures', refs }`, only when `accepts` has `image`). A pool item dragged inside a video page also
 * carries the app's picture MIME, so the items drag is read first; items of another session (`session` says which is this one) fall
 * through to the picture drop, which copies the picture in. With `onFiles` it takes files from the computer too (the ones of a kind
 * it accepts; `props` then marks the element `data-file-drop`, the one place the app lets OS files land). Spread `props` on the
 * element; `over` is true while a drag rests on it, `files` while that drag is of files. The hook only reports the drop: the owner
 * checks it and says why not.
 */
export function useItemDrop({ accepts, session, onDrop, onFiles, onFilesError, disabled = false }: {
  accepts: readonly Kind[]
  session?: string
  onDrop: (drop: TimelineDrop) => void
  onFiles?: (files: File[]) => void
  /** a picture dragged in from the web could not be fetched */
  onFilesError?: (message: string) => void
  disabled?: boolean
}) {
  const [itemsOver, setItemsOver] = useState(false)
  const [filesOver, setFilesOver] = useState(false)
  const depth = useRef(0)
  const fileDepth = useRef(0)
  const takesPictures = accepts.includes('image')
  const takesFiles = Boolean(onFiles) && !disabled
  const pictures = usePictureDrop({
    onDrop: (items) => onDrop({ kind: 'pictures', refs: items.map((item) => item.ref) }),
    accept: () => takesPictures,
    disabled: disabled || !takesPictures,
  })
  const props = {
    ...(takesFiles ? { 'data-file-drop': '' } : {}),
    onDragEnter(event: DragEvent<HTMLElement>) {
      if (disabled) return
      if (takesFiles && (isFileDrag(event) || (takesPictures && isWebDrag(event.dataTransfer)))) {
        event.preventDefault()
        event.stopPropagation()
        if (fileDepth.current++ === 0 && filesFit(event.dataTransfer, accepts)) setFilesOver(true)
        return
      }
      if (!carriesItems(event)) return pictures.props.onDragEnter(event)
      event.preventDefault()
      event.stopPropagation()
      if (depth.current++ === 0) setItemsOver(true)
    },
    onDragOver(event: DragEvent<HTMLElement>) {
      if (disabled) return
      if (takesFiles && (isFileDrag(event) || (takesPictures && isWebDrag(event.dataTransfer)))) {
        event.preventDefault()
        event.stopPropagation()
        event.dataTransfer.dropEffect = filesFit(event.dataTransfer, accepts) ? 'copy' : 'none'
        return
      }
      if (!carriesItems(event)) return pictures.props.onDragOver(event)
      event.preventDefault()
      event.stopPropagation()
      event.dataTransfer.dropEffect = 'copy'
    },
    onDragLeave(event: DragEvent<HTMLElement>) {
      if (disabled) return
      if (takesFiles && (isFileDrag(event) || (takesPictures && isWebDrag(event.dataTransfer)))) {
        event.stopPropagation()
        fileDepth.current = Math.max(0, fileDepth.current - 1)
        if (fileDepth.current === 0) setFilesOver(false)
        return
      }
      if (!carriesItems(event)) return pictures.props.onDragLeave(event)
      event.stopPropagation()
      depth.current = Math.max(0, depth.current - 1)
      if (depth.current === 0) setItemsOver(false)
    },
    onDrop(event: DragEvent<HTMLElement>) {
      if (disabled) return
      if (takesFiles && (isFileDrag(event) || (takesPictures && isWebDrag(event.dataTransfer)))) {
        event.preventDefault()
        event.stopPropagation()
        fileDepth.current = 0
        setFilesOver(false)
        if (!isFileDrag(event)) {
          // a picture from a web page or another browser: only its address came along
          webDropFiles(event.dataTransfer).then((files) => { if (files.length) onFiles?.(files) })
            .catch((cause: unknown) => onFilesError?.(cause instanceof Error ? cause.message : 'The picture could not be fetched.'))
          return
        }
        // a file the browser gives no type (often one dragged from another browser) is tried as a picture
        const files = Array.from(event.dataTransfer.files).filter((file) => fits(file.type, accepts) || (!file.type && takesPictures))
        if (files.length) onFiles?.(files)
        return
      }
      if (carriesItems(event)) {
        depth.current = 0
        setItemsOver(false)
        const dragged = readItems(event.dataTransfer.getData(VIDEO_ITEMS_MIME))
        if (dragged && (!session || dragged.session === session)) {
          event.preventDefault()
          event.stopPropagation()
          if (dragged.ids.length) onDrop({ kind: 'items', ids: dragged.ids })
          return
        }
      }
      pictures.props.onDrop(event)
    },
  }
  return { over: itemsOver || pictures.over || filesOver, files: filesOver, props }
}

/** What the slot takes beyond the kit's props: the session it belongs to (items dragged from another session arrive as app pictures instead). */
export type RoleSlotExtras = {
  session?: string
  /** the picture in it can be dragged out (to another slot, a list…): the owner fills the drag */
  onDragOut?: (event: DragEvent) => void
  /** a picture dragged in from the web could not be fetched */
  onFilesError?: (message: string) => void
}

/** The picture box: its shape, and how wide it grows (a compact slot stays smaller), left-aligned in a wider cell. */
const BOX: Record<NonNullable<RoleSlotProps['aspect']>, { shape: string; compact: string; regular: string }> = {
  video: { shape: 'aspect-video', compact: 'max-w-64', regular: 'max-w-96' },
  portrait: { shape: 'aspect-[3/4]', compact: 'max-w-36', regular: 'max-w-52' },
  square: { shape: 'aspect-square', compact: 'max-w-40', regular: 'max-w-60' },
  /** a picture card: one size for every picture of a sheet, whatever its shape (it fits inside, letterboxed) */
  card: { shape: 'aspect-[4/3]', compact: 'max-w-64', regular: 'max-w-64' },
}

/** A button of the slot's hover toolbar, over the picture. */
const TOOL = 'grid size-6 place-items-center rounded text-white/85 outline-none transition-colors hover:bg-white/15 hover:text-white focus-visible:ring-2 focus-visible:ring-white/70'

/**
 * A slot an input goes in: a drop zone that takes pool items and the app's pictures (`useItemDrop`), and
 * files from the computer when the owner takes them (`onFiles`). Empty, it is a dashed box that says what to drop (a click chooses one
 * when a `picker` is given); filled, the picture fills the box with its `{{name}}` or label under it, a click opens it, and a hover
 * toolbar has Choose another, Open, the owner's `menu` and Clear. What is wrong with it shows in red (`problem`), what it will do in
 * grey (`note`); `children` sit under them (an inline field, a button). It never decides what fits: the owner checks the drop and says
 * why not.
 */
export const RoleSlot = memo(function RoleSlot({ label, accepts, value, onDrop, onClear, onOpen, problem, note, target, compact = false, picker, aspect = 'video', menu, onFiles, children, session, onDragOut, onFilesError }: RoleSlotProps & RoleSlotExtras) {
  const drop = useItemDrop({ accepts, session, onDrop, onFiles, onFilesError })
  const Icon = ICON[accepts[0] ?? 'image']
  const sound = accepts.length > 0 && accepts.every((kind) => kind === 'audio')
  const words = accepts.length ? accepts.map((kind) => WORD[kind]).join(' or ') : 'file'
  const empty = picker ? `Drop a ${words}${accepts.length > 1 ? ',' : ''} or click to choose` : `Drop a ${words} here`
  const box = BOX[aspect]
  const frame = cn('relative w-full overflow-hidden rounded-lg', sound ? 'h-12' : cn(box.shape, compact ? box.compact : box.regular))
  const tools = (value && (picker || onOpen || onClear)) || (menu && menu.length > 0)
  // right-click: the same actions as the hover bar, as our own menu
  const contextItems = useMemo((): ContextMenuItem[] => [
    ...value && onOpen ? [{ label: 'Open', icon: Maximize2, onSelect: onOpen }] : [],
    ...(menu ?? []),
    ...value && onClear ? [null, { label: 'Take it out', icon: X, destructive: true, onSelect: onClear }] : [],
  ], [value, onOpen, menu, onClear])
  const dropping = drop.over ? drop.files ? 'Drop to use' : value ? 'Drop to replace' : 'Let go to drop' : null

  return <div role="group" aria-label={label} data-video-slot={target} {...drop.props} className="flex min-w-0 flex-col gap-1.5">
    <span className="truncate text-[12px] leading-5 font-medium text-foreground/80" title={label}>{label}</span>
    <ContextMenu items={contextItems}><div className={cn('group/slot', frame, value ? 'border border-border bg-muted' : '', problem && 'ring-1 ring-destructive/60')}>
      {value
        ? <button type="button" data-bit-free draggable={Boolean(onDragOut)} onDragStart={onDragOut} onClick={onOpen} disabled={!onOpen} aria-label={onOpen ? `Open ${value.label}` : value.label} title={value.label}
            className="absolute inset-0 block size-full rounded-[inherit] outline-none focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:ring-inset enabled:cursor-zoom-in">
            {value.thumb
              ? <img src={value.thumb} alt="" draggable={false} decoding="async" className="size-full object-contain" />
              : sound
                ? <span className="flex size-full items-center gap-2 px-3 text-left"><AudioLines aria-hidden className="size-4 shrink-0 text-muted-foreground" /><span className="min-w-0 truncate text-[12px] text-foreground">{value.label}</span></span>
                : <Icon aria-hidden className="absolute top-1/2 left-1/2 size-6 -translate-x-1/2 -translate-y-1/2 text-muted-foreground/50" />}
          </button>
        : (() => {
            const area = cn('flex size-full flex-col items-center justify-center gap-1.5 rounded-[inherit] border border-dashed border-foreground/25 px-3 text-center text-[12px] leading-snug text-muted-foreground transition-colors',
              sound && 'flex-row gap-2')
            const text = <><Icon aria-hidden className="size-4 shrink-0 opacity-60" /><span>{empty}</span></>
            return picker
              ? picker(<button type="button" className={cn(area, 'outline-none hover:border-primary/60 hover:bg-muted/30 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50')}>{text}</button>)
              : <div className={area}>{text}</div>
          })()}
      {tools
        ? <div className="absolute top-1 right-1 z-10 flex items-center gap-px rounded-md bg-black/55 p-0.5 opacity-0 backdrop-blur-sm transition-opacity group-hover/slot:opacity-100 group-focus-within/slot:opacity-100">
            {value && picker ? picker(<button type="button" aria-label="Choose another" title="Choose another" className={TOOL}><Replace className="size-3.5" /></button>) : null}
            {value && onOpen ? <button type="button" data-bit-free aria-label={`Open ${value.label}`} title="Open" onClick={onOpen} className={TOOL}><Maximize2 className="size-3.5" /></button> : null}
            {menu && menu.length ? <ActionMenu label={`More for ${label}`} items={menu} className="size-6 text-white/85 hover:bg-white/15 hover:text-white" /> : null}
            {value && onClear ? <button type="button" aria-label={`Clear ${label}`} title="Clear" onClick={onClear} className={cn(TOOL, 'hover:text-red-300')}><X className="size-3.5" /></button> : null}
          </div>
        : null}
      {dropping
        ? <div aria-hidden className="pointer-events-none absolute inset-0 z-20 grid place-items-center rounded-[inherit] border-2 border-dashed border-primary bg-primary/15 px-2 text-center text-[12px] font-medium text-primary backdrop-blur-[1px]">{dropping}</div>
        : null}
    </div></ContextMenu>
    {value
      ? value.name
        ? <p className="truncate text-[12px] font-medium text-foreground" title={value.name}>{value.name}</p>
        : sound ? null : <p className="truncate text-[12px] text-muted-foreground" title={value.label}>{value.label}</p>
      : null}
    {problem ? <p role="alert" className="text-[12px] leading-snug text-destructive">{problem}</p> : null}
    {note ? <p className="line-clamp-2 text-[12px] leading-snug text-muted-foreground" title={note}>{note}</p> : null}
    {children ? <div className="min-w-0">{children}</div> : null}
  </div>
})

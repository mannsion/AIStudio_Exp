import { ArrowUpRight, Folder, LoaderCircle, Plus, Trash2, type LucideIcon } from 'lucide-react'
import { memo, type ReactNode } from 'react'
import { startPictureDrag } from '~/components/pictures/drag'
import { Button } from '~/components/ui/button'
import type { DraggedPicture } from '~/lib/pictures/types'
import { PluginLink } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'

/*
 * The cards of the library pages. All are React.memo: they only help when the caller's props stay the same between
 * renders, so pass module-level or useCallback'd handlers (they get the card's `id`, so one handler serves every card),
 * and a `drag` array that is memoized per item. Compute `meta` as a string, not a node.
 *
 * ItemCard mapping:
 *   - Make SessionCard: href `/image/make/<id>`, cover scratchImageUrl, aspect '4/3', fallbackIcon Images,
 *     subtitle = concept, meta = "in <folder> · 3 images · date", busy = session.running, deleteLabel "Delete session",
 *     `drag` = the cover picture when it should be draggable.
 *   - model-studio SessionCard: href sessionHref(id), cover forgeRenderUrl, '4/3', Hammer, meta "N renders · mode · date".
 *   - image-edit BoardCard: no cover (omit `cover` for the icon tile look: fallbackIcon WandSparkles), subtitle = description,
 *     busy = board.queued, deleteLabel "Delete board".
 *   - video scratch Card: '16/9', Clapperboard, meta "<n takes> · <ago>", `coverBadge` for the take count overlay.
 *   - hero-designer hero-library: aspect '2/3' portraits, `onOpen` when a hero opens in a tab instead of a route.
 * FolderCard mapping: Make FolderCard and model-studio FolderCard (href, title, meta "2 sessions · 1 subfolder").
 * NewCard mapping: the dashed "New …" tile (hero-library "New hero", folder "New folder") with `onClick` or `href`.
 */

const ASPECT = { '4/3': 'aspect-[4/3]', '2/3': 'aspect-[2/3]', '1/1': 'aspect-square', '16/9': 'aspect-video' } as const

export type ItemCardProps = {
  id: string
  /** Opens through the plugin router; give this or `onOpen`. */
  href?: string
  onOpen?: (id: string) => void
  /** The cover picture's url; without one the fallback icon shows (and with `aspect` omitted, a compact icon-tile card). */
  cover?: string | null
  /** Overlay on the cover (a count, a duration). */
  coverBadge?: ReactNode
  fallbackIcon: LucideIcon
  aspect?: keyof typeof ASPECT
  title: string
  subtitle?: string
  meta?: string
  busy?: boolean
  onDelete?: (id: string) => void
  /** The delete button's label ("Delete session"); its aria-label is "<deleteLabel>: <title>". */
  deleteLabel?: string
  /** Makes the cover draggable as these pictures (keep the array stable). */
  drag?: DraggedPicture[]
}

function ItemCardView({ id, href, onOpen, cover, coverBadge, fallbackIcon: Icon, aspect, title, subtitle, meta, busy, onDelete, deleteLabel = 'Delete', drag }: ItemCardProps) {
  const body = <>
    {aspect
      ? <div className={cn('relative bg-muted/50', ASPECT[aspect])} draggable={drag?.length ? true : undefined}
        onDragStart={drag?.length ? (event) => startPictureDrag(event, drag) : undefined}>
        {cover
          ? <img src={cover} alt="" loading="lazy" draggable={false} className="size-full object-cover" />
          : <div className="flex size-full items-center justify-center"><Icon className="size-10 text-muted-foreground/40" /></div>}
        {coverBadge ? <span className="absolute bottom-1.5 left-1.5 rounded bg-black/70 px-1.5 py-0.5 text-[10px] font-medium text-white">{coverBadge}</span> : null}
      </div>
      : <span className="mx-4 mt-4 flex size-9 items-center justify-center rounded-md bg-primary/10 text-primary"><Icon className="size-4" /></span>}
    <div className={cn('flex min-w-0 flex-1 flex-col gap-1', aspect ? 'p-3' : 'px-4 pb-4')}>
      <h3 className="truncate font-sans text-ui font-semibold">{title}</h3>
      {subtitle ? <p className="line-clamp-2 text-small text-muted-foreground">{subtitle}</p> : null}
      {meta || busy ? <p className="mt-auto flex items-center gap-1 pt-1 text-[10px] text-muted-foreground">
        {busy ? <LoaderCircle className="size-3 shrink-0 animate-spin text-primary" /> : null}
        <span className="truncate">{meta}</span>
      </p> : null}
    </div>
  </>
  const frame = 'flex h-full w-full flex-col overflow-hidden rounded-lg border border-border bg-card text-left transition-colors group-hover:border-primary/50'
  return <div className="group relative min-w-0">
    {href
      ? <PluginLink href={href} className={frame}>{body}</PluginLink>
      : <button type="button" onClick={() => onOpen?.(id)} className={frame}>{body}</button>}
    {onDelete
      ? <Button size="icon-sm" variant="secondary" aria-label={`${deleteLabel}: ${title}`} title={deleteLabel} onClick={() => onDelete(id)}
        className="absolute top-2 right-2 opacity-0 shadow transition-opacity group-hover:opacity-100 focus-visible:opacity-100 hover:bg-destructive hover:text-white"><Trash2 className="size-3.5" /></Button>
      : null}
  </div>
}

export const ItemCard = memo(ItemCardView)

/** A folder as a card: its name and what is inside. */
export const FolderCard = memo(function FolderCard({ href, title, meta }: { href: string; title: string; meta?: string }) {
  return <PluginLink href={href} className="group flex min-w-0 items-start gap-3 rounded-lg border border-border bg-card p-3 transition-colors hover:border-primary/50">
    <span className="flex size-9 shrink-0 items-center justify-center rounded-md bg-primary/10 text-primary"><Folder className="size-4" /></span>
    <div className="min-w-0 flex-1">
      <h3 className="truncate font-sans text-ui font-semibold">{title}</h3>
      {meta ? <p className="mt-1 text-[10px] text-muted-foreground">{meta}</p> : null}
    </div>
    <ArrowUpRight className="mt-0.5 size-4 shrink-0 text-muted-foreground transition-colors group-hover:text-primary" />
  </PluginLink>
})

/** The dashed "New …" tile that sits among the cards. */
export const NewCard = memo(function NewCard({ label, href, onClick, icon: Icon = Plus }: { label: string; href?: string; onClick?: () => void; icon?: LucideIcon }) {
  const look = 'flex min-h-24 w-full flex-col items-center justify-center gap-1 rounded-lg border border-dashed border-border p-4 text-small text-muted-foreground transition-colors hover:border-primary/50 hover:text-foreground'
  const inner = <><Icon className="size-5" />{label}</>
  return href ? <PluginLink href={href} className={look}>{inner}</PluginLink> : <button type="button" onClick={onClick} className={look}>{inner}</button>
})

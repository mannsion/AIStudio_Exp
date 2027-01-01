import { ExternalLink, ImagePlus, Pencil, RotateCcw, Square, Trash2, TriangleAlert, Upload } from 'lucide-react'
import { memo, useRef, useState } from 'react'
import { ActionMenu, type MenuEntry } from '~/components/ui/action-menu'
import { Button } from '~/components/ui/button'
import { ContextMenu } from '~/components/ui/context-menu'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import type { Appearance, Drawing, DrawingView, Entity, EntityKind } from '../../contracts/types'
import { ItemThumb } from '../kit/item-thumb'
import { useOpenItem } from '../kit/item-viewer'
import { useItem, useScripts } from '../state/hooks'
import { EditDrawingDialog } from './edit-drawing-dialog'

/** The fixed shape of a drawing box by kind: people are tall, objects square, places wide. */
export const TILE_SHAPE: Record<EntityKind, string> = { character: 'aspect-[3/4]', outfit: 'aspect-[3/4]', object: 'aspect-square', place: 'aspect-video' }

/**
 * One cell of the appearance grid: a drawing slot of fixed shape. Empty: Draw. Being made: the picture's own progress. Made: the
 * picture, used by the shots at once. Failed: the reason and Retry. Its "..." menu and its right-click menu hold the rest (redraw,
 * edit, upload, open large, remove).
 */
export const DrawingTile = memo(function DrawingTile({ entity, appearance, view, side, drawing, title, among }: {
  entity: Entity
  appearance: Appearance
  view: DrawingView
  side: string | null
  drawing: Drawing | null
  /** what the cell is called in messages ("June, front") */
  title: string
  /** the ready drawings of the appearance in view order, for the viewer's arrows */
  among?: readonly string[]
}) {
  const { staleDrawing, actions } = useScripts()
  const item = useItem(drawing?.item ?? null)
  const openItem = useOpenItem()
  const picker = useRef<HTMLInputElement>(null)
  const [editing, setEditing] = useState(false)

  const working = item?.state === 'queued' || item?.state === 'running'
  const failed = item?.state === 'failed' || item?.state === 'cancelled'
  const ready = item?.state === 'ready'
  // why the picture no longer matches the World, or null
  const stale = item ? staleDrawing(item) : null

  const draw = () => actions.draw({ entity: entity.id, appearance: appearance.id, view, side })
  // a character's front made again from its words, not an edit of the one it has (Edit… changes the one it has)
  const isFront = entity.kind === 'character' && view === 'front' && side === null
  const redrawFront = () => actions.draw({ entity: entity.id, appearance: appearance.id, view, side, redraw: true })
  // a worn outfit is shown on whoever wears it (their dressed look): it needs no picture of its own
  const worn = entity.kind === 'outfit'
  const remove = () => actions.change({ type: 'drawing.set', entity: entity.id, appearance: appearance.id, view, side, item: null })
  const upload = (files: FileList | null) => {
    const list = files ? Array.from(files) : []
    if (list.length) void actions.upload(list.slice(0, 1), { entity: entity.id, appearance: appearance.id, drawing: drawing?.id ?? null, view, shot: null, role: null })
    if (picker.current) picker.current.value = ''
  }
  const openLarge = () => {
    if (item) openItem(item.id, among ?? [item.id])
  }

  const entries: MenuEntry[] = [
    isFront && item
      ? { label: 'Redraw front', icon: RotateCcw, disabled: working, onSelect: () => void redrawFront() }
      : { label: item ? 'Redraw' : 'Draw', icon: RotateCcw, disabled: working, onSelect: () => void draw() },
    { label: 'Edit…', icon: Pencil, disabled: !ready, onSelect: () => setEditing(true) },
    { label: 'Upload…', icon: Upload, onSelect: () => picker.current?.click() },
    { label: 'Open large', icon: ExternalLink, disabled: !ready, onSelect: openLarge },
    working && item ? { label: 'Stop', icon: Square, onSelect: () => void actions.cancel(item.id) } : null,
    item ? { label: 'Remove', icon: Trash2, destructive: true, onSelect: () => void remove() } : null,
  ]
  const menu = entries.filter((entry): entry is NonNullable<MenuEntry> => entry !== null)

  return <ContextMenu items={menu}>
    <div className={cn('group relative w-full overflow-hidden rounded-md border bg-muted/40', TILE_SHAPE[entity.kind] ?? 'aspect-square',
      failed ? 'border-destructive/60' : 'border-border/60')}>
      {item && !failed
        ? <ItemThumb item={item} thumb className="absolute inset-0 size-full" onOpen={ready ? openLarge : undefined} />
        : null}
      {!item && worn
        ? <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 p-2 text-center">
            <p className="text-[11px] text-muted-foreground">No picture needed while worn</p>
            <Button size="xs" variant="ghost" aria-label={`Draw ${title} anyway`} onClick={() => void draw()}><ImagePlus className="size-3" />Draw anyway</Button>
          </div>
        : null}
      {!item && !worn
        ? <div className="absolute inset-0 flex items-center justify-center">
            <Button size="sm" variant="outline" aria-label={`Draw ${title}`} onClick={() => void draw()}><ImagePlus className="size-3.5" />Draw</Button>
          </div>
        : null}
      {failed
        ? <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 p-2 text-center">
            <p role="alert" className="line-clamp-4 text-[11px] text-destructive">{item?.error || (item?.state === 'cancelled' ? 'Stopped.' : 'The drawing failed.')}</p>
            <Button size="xs" variant="outline" aria-label={`Retry ${title}`} onClick={() => void draw()}><RotateCcw className="size-3" />Retry</Button>
          </div>
        : null}
      {stale
        ? <>
            <Tip label={`Out of date: ${stale}`}>
              <span role="img" aria-label={`Out of date: ${stale}`} className="absolute right-1 top-1 flex size-5 items-center justify-center rounded bg-amber-500 text-white shadow-sm"><TriangleAlert className="size-3" aria-hidden /></span>
            </Tip>
            <Button size="xs" variant="outline" aria-label={`Redraw ${title}`} disabled={working} onClick={() => void (isFront ? redrawFront() : draw())}
              className="absolute bottom-1 right-1 bg-background/90 opacity-0 transition-opacity focus-visible:opacity-100 group-focus-within:opacity-100 group-hover:opacity-100"><RotateCcw className="size-3" />Redraw</Button>
          </>
        : null}
      {item?.recipe?.tagsFromWords === true
        ? <p className="absolute inset-x-1 bottom-1 rounded bg-background/90 px-1.5 py-0.5 text-[10px] leading-tight text-amber-600 dark:text-amber-400">Drawn from the card's words: add tags for a better drawing</p>
        : null}
      <ActionMenu label={`${title} actions`} items={menu} className="absolute left-1 top-1 bg-background/80 opacity-0 transition-opacity focus-visible:opacity-100 group-focus-within:opacity-100 group-hover:opacity-100" />
      <input ref={picker} type="file" accept="image/*" hidden aria-label={`Upload ${title}`} onChange={(event) => upload(event.target.files)} />
      {item && ready ? <EditDrawingDialog open={editing} onOpenChange={setEditing} itemId={item.id} title={title} /> : null}
    </div>
  </ContextMenu>
})

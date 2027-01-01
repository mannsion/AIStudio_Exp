import { Film, ImagePlus, RefreshCw, Trash2, X } from 'lucide-react'
import { Button } from '~/components/ui/button'
import { plural } from '~/lib/format'

/** What the selection can do right now; a count of 0 disables its button. */
export type SelectionCounts = { selected: number; render: number; stale: number; frames: number }

/** The bar over the board while shots are selected: it acts on the selection, and each button says how many shots it will touch. */
export function SelectionBar({ counts, onRender, onRerender, onFrames, onDelete, onClear }: {
  counts: SelectionCounts
  onRender: () => void
  onRerender: () => void
  onFrames: () => void
  onDelete: () => void
  onClear: () => void
}) {
  return <div role="toolbar" aria-label="Selected shots" className="flex items-center gap-1.5">
    <span className="text-small text-muted-foreground tabular-nums">{counts.selected} selected</span>
    <Button variant="outline" size="xs" aria-label="Render the selected shots" disabled={counts.render === 0} onClick={onRender}>
      <Film className="size-3.5" aria-hidden />Render{counts.render > 0 ? ` ${plural(counts.render, 'shot')}` : ''}
    </Button>
    <Button variant="outline" size="xs" aria-label="Rerun the selected shots whose take is out of date" disabled={counts.stale === 0} onClick={onRerender}>
      <RefreshCw className="size-3.5" aria-hidden />Rerun out of date{counts.stale > 0 ? ` (${counts.stale})` : ''}
    </Button>
    <Button variant="outline" size="xs" aria-label="Make first frames for the selected shots" disabled={counts.frames === 0} onClick={onFrames}>
      <ImagePlus className="size-3.5" aria-hidden />Make frames{counts.frames > 0 ? ` (${counts.frames})` : ''}
    </Button>
    <Button variant="outline" size="xs" aria-label="Delete the selected shots" className="text-destructive" onClick={onDelete}>
      <Trash2 className="size-3.5" aria-hidden />Delete
    </Button>
    <Button variant="ghost" size="icon-sm" aria-label="Clear the selection" onClick={onClear}><X className="size-3.5" /></Button>
  </div>
}

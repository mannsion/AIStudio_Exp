/*
 * The thin "+ Add shot" line between shot blocks and the "+ Add scene" line after a scene. Both stay in the tab order; the label
 * is faint until the line is hovered or focused, so the page reads as a script and not as a form.
 */
import { Plus } from 'lucide-react'
import { cn } from '~/lib/utils'

function AddLine({ label, onAdd, strong }: { label: string; onAdd: () => void; strong?: boolean }) {
  return (
    <button
      type="button"
      aria-label={label}
      onClick={onAdd}
      className={cn(
        'group/add flex w-full items-center gap-2 rounded text-[11px] text-muted-foreground/60 outline-none transition-colors hover:text-foreground focus-visible:text-foreground focus-visible:ring-2 focus-visible:ring-ring/40',
        strong ? 'py-2' : 'py-0.5',
      )}
    >
      <span className="h-px flex-1 bg-border/50 group-hover/add:bg-border" />
      <span className="flex items-center gap-1"><Plus className="size-3" />{label}</span>
      <span className="h-px flex-1 bg-border/50 group-hover/add:bg-border" />
    </button>
  )
}

export const AddShotButton = ({ onAdd }: { onAdd: () => void }) => <AddLine label="Add shot" onAdd={onAdd} />
export const AddSceneButton = ({ onAdd }: { onAdd: () => void }) => <AddLine label="Add scene" onAdd={onAdd} strong />

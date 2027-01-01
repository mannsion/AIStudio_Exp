import { ChevronDown, ChevronRight } from 'lucide-react'
import type { ReactNode } from 'react'
import { useRemembered } from '../state/hooks'

/** A titled part of Shot focus that folds; whether it is folded is remembered per script. */
export function Section({ id, title, action, children }: { id: string; title: string; action?: ReactNode; children: ReactNode }) {
  const [open, setOpen] = useRemembered<boolean>(`focus.open.${id}`, true)
  const Chevron = open ? ChevronDown : ChevronRight
  return <section aria-label={title} className="space-y-2">
    <div className="flex items-center justify-between gap-2">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="flex items-center gap-1 rounded text-ui font-medium outline-none focus-visible:ring-2 focus-visible:ring-ring/50">
        <Chevron className="size-3.5 text-muted-foreground" aria-hidden />{title}
      </button>
      {open ? action : null}
    </div>
    {open ? children : null}
  </section>
}

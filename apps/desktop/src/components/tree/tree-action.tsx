import type { ReactNode } from 'react'
import { cn } from '~/lib/utils'

/** A quick button at the end of a tree row (shown while the row is hovered). */
export function TreeAction({ label, onClick, destructive = false, disabled = false, children }: { label: string; onClick?: () => void; destructive?: boolean; disabled?: boolean; children: ReactNode }) {
  return <button type="button" aria-label={label} title={label} disabled={disabled} onClick={onClick}
    className={cn('grid size-5 place-items-center rounded text-muted-foreground disabled:opacity-40', destructive ? 'hover:bg-destructive/15 hover:text-destructive' : 'hover:bg-sidebar-accent hover:text-foreground')}>{children}</button>
}

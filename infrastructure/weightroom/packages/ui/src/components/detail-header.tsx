import { ExternalLink } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '../lib/utils.ts'

export type DetailHeaderProps = {
  title: string
  /** the source's own page for it */
  href?: string
  /** kind, family, type, task, library, … */
  badges?: ReactNode
  /** downloads, likes, dates, … in one muted row */
  facts?: ReactNode
  /** the primary action (the download action), top right */
  action?: ReactNode
  className?: string
}

/** The top of a model's detail, the same for every source: name and link, badges, facts, the action. */
export function DetailHeader({ title, href, badges, facts, action, className }: DetailHeaderProps) {
  return (
    <div className={cn('flex flex-wrap items-start justify-between gap-3', className)}>
      <div className="flex min-w-0 flex-col gap-1.5">
        <div className="flex min-w-0 items-center gap-2">
          <h2 className="truncate text-base font-semibold" title={title}>{title}</h2>
          {href && (
            <a href={href} target="_blank" rel="noreferrer" aria-label="Open the source page" className="shrink-0 text-muted-foreground hover:text-foreground">
              <ExternalLink className="size-3.5" />
            </a>
          )}
        </div>
        {badges && <div className="flex flex-wrap items-center gap-1.5">{badges}</div>}
        {facts && <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-small text-muted-foreground">{facts}</div>}
      </div>
      {action}
    </div>
  )
}

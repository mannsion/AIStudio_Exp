import { LoaderCircle, type LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '~/lib/utils'

/*
 * The empty and loading states of a page.
 *
 * EmptyState replaces the dashed box pages wrote by hand:
 *   - variant 'box': image-edit boards-page's "No boards yet" block,
 *     scratch-home's "no sessions" block; `children` is the sentence, `action` the button under it.
 *   - variant 'inline': the one-line dashed notes in image-edit/make scope-page ("No folders here yet.", "No sessions here
 *     yet."), model-studio home-page ("No sessions yet…", "No Qwen-Image engine line…"); no icon, `title` is the sentence.
 * LoadingLine replaces `<p className="text-ui text-muted-foreground">Loading boards…</p>`: `what` is "boards".
 */

/** A dashed box ('box': icon, title, text, action) or a one-line dashed note ('inline': just the title). */
export function EmptyState({ icon: Icon, title, children, action, variant = 'box', className }: {
  icon?: LucideIcon; title: ReactNode; children?: ReactNode; action?: ReactNode; variant?: 'box' | 'inline'; className?: string
}) {
  if (variant === 'inline') {
    return <p className={cn('rounded-lg border border-dashed border-border px-4 py-3 text-small text-muted-foreground', className)}>{title}{children ? <> {children}</> : null}</p>
  }
  return <div className={cn('flex flex-col items-center gap-2 rounded-xl border border-dashed border-border p-10 text-center text-muted-foreground', className)}>
    {Icon ? <Icon className="size-10 text-muted-foreground/50" /> : null}
    <p className="text-ui font-medium text-foreground">{title}</p>
    {children ? <div className="max-w-sm text-small">{children}</div> : null}
    {action ? <div className="mt-3 flex justify-center">{action}</div> : null}
  </div>
}

/** "Loading boards…" with a small spinner. */
export function LoadingLine({ what, className }: { what: string; className?: string }) {
  return <p role="status" className={cn('flex items-center gap-1.5 text-ui text-muted-foreground', className)}>
    <LoaderCircle className="size-3.5 animate-spin" />Loading {what}…
  </p>
}

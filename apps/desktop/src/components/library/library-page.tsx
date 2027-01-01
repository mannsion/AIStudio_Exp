import type { ReactNode } from 'react'
import { cn } from '~/lib/utils'
import { Button } from '~/components/ui/button'
import { LoadingLine } from '~/components/ui/empty-state'

/*
 * The frame of every library landing page: the view's whole width (a fluid desktop app: no centred column), `p-6`, a serif h1 with its intro, actions at the right, then
 * the error, the loading line or the empty state, or the children.
 *
 * Mapping:
 *   - image-edit boards-page (Bulk): title "Bulk", intro, actions = the "New board" button, error = boards.error / drop error,
 *     loading = boards.isPending, empty = `<EmptyState>` when the list is empty (children are the `LibraryGrid`). Keep the
 *     page's own PictureDropZone around it.
 *   - video/scratch scratch-home: same, toolbar = the recent-takes strip.
 *   - image-edit/make scope-page and model-studio home-page / library: sections of cards go in `children` as several
 *     `LibraryGrid`s (use `toolbar` for search and sort controls).
 *   - hero-designer hero-library, image-edit sessions-page and the Image / Video home pages: title, intro, children.
 *
 * `eyebrow` is a small line above the title (a breadcrumb, a kind).
 * Pass `empty` (a node) to replace the children, `loading` to show "Loading…" instead. `error` is a message; give `onRetry`
 * to get a Retry button. Props that are objects (`actions`, `toolbar`) should be memoized by the caller if the page re-renders
 * often; the frame itself does no work of its own.
 */

export function LibraryPage({ eyebrow, title, intro, actions, toolbar, error, onRetry, loading, empty, children, className }: {
  /** A small line above the title. */
  eyebrow?: ReactNode
  title: ReactNode
  intro?: ReactNode
  actions?: ReactNode
  /** A row under the header (search, sort, a strip). */
  toolbar?: ReactNode
  error?: string | null
  onRetry?: () => void
  /** What is loading ("boards"): shows the loading line instead of the content. */
  loading?: string | false
  /** Shown instead of the children when there is nothing to list. */
  empty?: ReactNode
  children?: ReactNode
  className?: string
}) {
  return <div className="h-full min-h-0 overflow-y-auto">
    <div className={cn('flex w-full flex-col gap-5 p-6', className)}>
      <header className="flex flex-wrap items-center gap-3">
        <div className="min-w-0 flex-1">
          {eyebrow ? <div className="text-small text-muted-foreground">{eyebrow}</div> : null}
          <h1 className="font-serif text-heading font-semibold">{title}</h1>
          {intro ? <p className="text-small text-muted-foreground">{intro}</p> : null}
        </div>
        {actions ? <div className="flex shrink-0 items-center gap-2">{actions}</div> : null}
      </header>
      {toolbar}
      {error ? <p role="alert" className="flex items-center gap-2 text-small text-destructive">
        <span>{error}</span>
        {onRetry ? <Button size="sm" variant="outline" onClick={onRetry}>Retry</Button> : null}
      </p> : null}
      {loading ? <LoadingLine what={loading} /> : empty ?? children}
    </div>
  </div>
}

const MIN = { '12rem': 'grid-cols-[repeat(auto-fill,minmax(12rem,1fr))]', '14rem': 'grid-cols-[repeat(auto-fill,minmax(14rem,1fr))]', '15rem': 'grid-cols-[repeat(auto-fill,minmax(15rem,1fr))]' } as const

/** The auto-fill grid of cards. */
export function LibraryGrid({ min = '14rem', children, className }: { min?: keyof typeof MIN; children: ReactNode; className?: string }) {
  return <div className={cn('grid gap-3', MIN[min], className)}>{children}</div>
}

import { type ReactNode, useEffect, useRef } from 'react'
import { cn } from '../lib/utils.ts'
import { Skeleton } from '../primitives/skeleton.tsx'
import { ModelCard, type ModelCardProps } from './model-card.tsx'

export type InfiniteGridProps = {
  children: ReactNode
  /** the grid's columns (Tailwind classes); default: image cards */
  columns?: string
  /** fetching the next page (shows trailing skeletons, not a full-grid spinner) */
  loading?: boolean
  /** one placeholder while a page loads; default: an image card's shape */
  skeleton?: ReactNode
  hasMore?: boolean
  onLoadMore?: () => void
  className?: string
}

const CARD_COLUMNS = 'grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6'

/**
 * A responsive grid with an `IntersectionObserver` sentinel for "load more". Not virtualized —
 * search pages and library pages are small enough that plain DOM holds up; a host with very large
 * grids can replace it with its own virtualized list.
 */
export function InfiniteGrid({ children, columns = CARD_COLUMNS, loading, skeleton, hasMore, onLoadMore, className }: InfiniteGridProps) {
  const sentinelRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!hasMore || !onLoadMore) return
    const node = sentinelRef.current
    if (!node) return
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) onLoadMore()
    }, { rootMargin: '400px' })
    observer.observe(node)
    return () => observer.disconnect()
  }, [hasMore, onLoadMore])

  return (
    <div className={cn('flex flex-col gap-3', className)}>
      <div className={cn('grid gap-3', columns)}>
        {children}
        {loading && Array.from({ length: 6 }, (_, index) => <div key={`skeleton-${index}`}>{skeleton ?? <Skeleton className="aspect-[3/4.6] w-full" />}</div>)}
      </div>
      {hasMore && <div ref={sentinelRef} aria-hidden className="h-1" />}
    </div>
  )
}

export type ModelGridItem = ModelCardProps & { id: string }

export type ModelGridProps = {
  items: ModelGridItem[]
  onSelect?: (id: string) => void
  loading?: boolean
  hasMore?: boolean
  onLoadMore?: () => void
  className?: string
}

/** Image cards in an `InfiniteGrid`. */
export function ModelGrid({ items, onSelect, loading, hasMore, onLoadMore, className }: ModelGridProps) {
  return (
    <InfiniteGrid loading={loading} hasMore={hasMore} onLoadMore={onLoadMore} className={className}>
      {items.map((item) => <ModelCard key={item.id} {...item} onClick={() => onSelect?.(item.id)} />)}
    </InfiniteGrid>
  )
}

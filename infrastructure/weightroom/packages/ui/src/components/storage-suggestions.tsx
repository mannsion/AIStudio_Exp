import { ArrowRight } from 'lucide-react'
import { formatBytes } from '../lib/format.ts'
import type { Suggestion } from '../lib/storage-groups.ts'
import { cn } from '../lib/utils.ts'
import { Button } from '../primitives/button.tsx'

export type StorageSuggestionsProps = {
  suggestions: readonly Suggestion[]
  onReview: (suggestion: Suggestion) => void
  className?: string
}

/** Clean-ups worked out from the records. Nothing is removed here: "Review" filters the list and ticks the items, and the usual confirm follows. */
export function StorageSuggestions({ suggestions, onReview, className }: StorageSuggestionsProps) {
  if (suggestions.length === 0) return null
  return (
    <section className={cn('flex flex-col gap-2', className)}>
      <div>
        <h2 className="text-base font-semibold">Suggested clean-ups</h2>
        <p className="text-small text-muted-foreground">Worked out from what is on disk and what AIStudio uses. Nothing is removed until you review it and confirm.</p>
      </div>
      <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-3">
        {suggestions.map((item) => (
          <div key={item.id} className="flex flex-col gap-1 rounded-lg border border-border bg-card p-3">
            <div className="flex items-baseline justify-between gap-2">
              <h3 className="text-ui font-medium">{item.label}</h3>
              <span className="whitespace-nowrap text-ui tabular-nums">{item.count} · <span className="font-semibold">{formatBytes(item.bytes)}</span></span>
            </div>
            <p className="flex-1 text-small text-muted-foreground">{item.hint}</p>
            <Button variant="outline" size="xs" className="self-start" onClick={() => onReview(item)}>Review and select<ArrowRight className="size-3.5" /></Button>
          </div>
        ))}
      </div>
    </section>
  )
}

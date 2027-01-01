import { useMemo } from 'react'
import { EmptyState } from '~/components/ui/empty-state'
import { cn } from '~/lib/utils'
import type { MergeCandidate, MergeExperiment } from '~/plugins/model-studio/contracts/merge'
import { architectureView } from '~/plugins/model-studio/domain/merge/architectures'
import { diffRecipes } from '~/plugins/model-studio/domain/merge/diff'

/** A diff value as text: numbers to three places, everything else as it is, nothing as a dash. */
function show(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'number') return Number.isInteger(value) ? String(value) : String(Math.round(value * 1000) / 1000)
  if (typeof value === 'string') return value
  try { return JSON.stringify(value) } catch { return String(value) }
}

/**
 * What differs between two candidates' recipes (domain `diffRecipes`): methods, params, inputs, weights per band, components,
 * LoRAs and the output, one row per change with the path it is at, the left value and the right value.
 */
export function RecipeDiff({ experiment, a, b }: { experiment: MergeExperiment; a: MergeCandidate; b: MergeCandidate }) {
  const rows = useMemo(() => {
    const architecture = experiment.architecture ?? a.recipe.architecture
    const view = architectureView(architecture, 'model', experiment.blocks.model ?? [])
    return diffRecipes(a.recipe, b.recipe, view, experiment.sources)
  }, [experiment, a, b])
  return <section data-merge="recipe-diff" aria-label="Recipe difference" className="space-y-2">
    <div className="flex flex-wrap items-baseline gap-2">
      <h3 className="font-serif text-ui font-semibold">Recipe difference</h3>
      <span className="text-small text-muted-foreground">{rows.length ? `${rows.length} ${rows.length === 1 ? 'change' : 'changes'}` : ''}</span>
    </div>
    {rows.length
      ? <div className="overflow-hidden rounded-lg border border-border">
        <table className="w-full table-fixed text-small">
          <thead className="bg-muted/50 text-left text-[11px] text-muted-foreground">
            <tr><th className="w-[38%] px-2 py-1.5 font-medium">What</th><th className="px-2 py-1.5 font-medium">{a.name}</th><th className="px-2 py-1.5 font-medium">{b.name}</th></tr>
          </thead>
          <tbody>
            {rows.map((row, index) => <tr key={`${row.path}-${index}`} className={cn('border-t border-border align-top', index % 2 ? 'bg-muted/10' : '')}>
              <td className="px-2 py-1.5"><span className="block truncate" title={row.path}>{row.label}</span><span className="block truncate font-mono text-[10px] text-muted-foreground">{row.path}</span></td>
              <td className="px-2 py-1.5 tabular-nums text-destructive/90"><span className="break-words">{show(row.from)}</span></td>
              <td className="px-2 py-1.5 tabular-nums text-emerald-700 dark:text-emerald-400"><span className="break-words">{show(row.to)}</span></td>
            </tr>)}
          </tbody>
        </table>
      </div>
      : <EmptyState variant="inline" title="The two recipes are the same.">They may still differ in seed or when they were made.</EmptyState>}
  </section>
}

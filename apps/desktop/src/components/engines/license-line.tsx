import { ExternalLink } from 'lucide-react'
import { useEngines } from '~/lib/catalog/context'
import { cn } from '~/lib/utils'

/**
 * The licence an engine declares (app/catalog `engines`, `license`): the note the app shows wherever the engine is named ("Made
 * with MiniMax H3") and the licence's name as a link that opens in a new tab. `chip` is the small muted pill beside an engine's
 * name; `line` is a sentence under a page's tabs or in a settings section. Nothing renders for an engine without a licence.
 */
export function EngineLicense({ engineId, variant, className }: { engineId: string; variant: 'chip' | 'line'; className?: string }) {
  const license = useEngines().get(engineId)?.license
  if (!license) return null
  const link = <a href={license.url} target="_blank" rel="noopener noreferrer" title="Opens the licence in a new tab"
    className="inline-flex min-w-0 items-center gap-1 font-medium text-foreground/80 underline-offset-2 outline-none hover:text-foreground hover:underline focus-visible:ring-2 focus-visible:ring-ring/50">
    <span className="truncate">{license.name}</span>
    <ExternalLink aria-hidden className="size-3 shrink-0" />
  </a>
  if (variant === 'chip') {
    return <span className={cn('inline-flex max-w-full min-w-0 items-center gap-1.5 rounded-full border border-border/70 px-2 py-px text-[11px] text-muted-foreground', className)}>
      <span className="min-w-0 truncate">{license.note}</span>
      {link}
    </span>
  }
  return <p className={cn('min-w-0 text-[12px] text-muted-foreground', className)}>{license.note} · {link}</p>
}

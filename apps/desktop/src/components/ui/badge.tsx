/**
 * The small labels, in one look.
 *
 * Replaces: Pill / StateBadge / Chip (scratch `ui.tsx`, scratch `rows/row-chips.tsx`), the local `Badge`
 * (image-edit/make `tool-views.tsx`, settings-engine `agent-doc-editor.tsx`), the scratchpad knowledge dialog's `Chip`, ai-queue's
 * `LaneChip` label. Swap in:
 *   <Badge tone="good">installed</Badge>                         // was <Badge tone="good"> / <Pill>
 *   <Badge shape="tag">{KIND_LABEL[kind]}</Badge>                 // the squarer label
 *   <StatusBadge state={take.state} tones={TAKE_TONES} />         // tones: { ready: 'good', rendering: 'accent', failed: 'bad' }
 *   <ToggleChip active={picked} onClick={toggle}>Anchor</ToggleChip>
 *   <ActionChip icon={Plus} onClick={add}>Add voice</ActionChip>  // a dense clickable chip that does something (not a toggle)
 */
import { Check, CircleAlert, Clock, LoaderCircle, type LucideIcon } from 'lucide-react'
import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { cn } from '~/lib/utils'

export type BadgeTone = 'muted' | 'good' | 'warn' | 'bad' | 'accent'

const TONE: Record<BadgeTone, string> = {
  muted: 'bg-muted text-muted-foreground',
  good: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-400',
  warn: 'bg-amber-500/15 text-amber-700 dark:text-amber-400',
  bad: 'bg-destructive/15 text-destructive',
  accent: 'bg-primary/15 text-primary',
}

/** A small label: `pill` is round, `tag` is square-cornered. */
export function Badge({ tone = 'muted', shape = 'tag', icon: Icon, title, className, children }: {
  tone?: BadgeTone; shape?: 'pill' | 'tag'; icon?: LucideIcon; title?: string; className?: string; children: ReactNode
}) {
  return <span title={title} className={cn('inline-flex max-w-full shrink-0 items-center gap-1 truncate px-1.5 py-0.5 text-[10px] font-medium',
    shape === 'pill' ? 'rounded-full' : 'rounded', TONE[tone], className)}>
    {Icon ? <Icon className="size-2.5 shrink-0" /> : null}{children}
  </span>
}

const STATE_ICON: Record<BadgeTone, LucideIcon> = { muted: Clock, good: Check, warn: Clock, bad: CircleAlert, accent: LoaderCircle }

/** A state as a pill: its tone from `tones` (muted when unlisted), its text from `labels` (else the state, capitalized); an accent state spins. */
export function StatusBadge({ state, tones, labels, className }: {
  state: string; tones: Record<string, BadgeTone>; labels?: Record<string, string>; className?: string
}) {
  const tone = tones[state] ?? 'muted'
  const Icon = STATE_ICON[tone]
  return <Badge tone={tone} shape="pill" className={cn('capitalize', className)}>
    <Icon className={cn('size-2.5 shrink-0', tone === 'accent' && 'animate-spin')} />{labels?.[state] ?? state}
  </Badge>
}

/** A small toggle: a reference picked, a kind chosen. Other button props (disabled, data-*) pass through. */
export function ToggleChip({ active, onClick, children, title, className, ...rest }: {
  active: boolean; onClick: () => void; children: ReactNode; title?: string; className?: string
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'onClick' | 'children' | 'title' | 'className' | 'type'>) {
  return <button {...rest} type="button" aria-pressed={active} title={title} onClick={onClick}
    className={cn('inline-flex max-w-full items-center gap-1 truncate rounded-full border px-2 py-0.5 text-[10px] outline-none focus-visible:ring-2 focus-visible:ring-ring/50 disabled:opacity-50',
      active ? 'border-primary bg-primary/15 text-primary' : 'border-border text-muted-foreground hover:border-primary/60 hover:text-foreground', className)}>{children}</button>
}

/** A dense clickable chip that runs an action (add, open, copy): not a toggle, so no pressed state. Button props pass through. */
export function ActionChip({ onClick, icon: Icon, children, title, tone = 'muted', className, ...rest }: {
  onClick: () => void; icon?: LucideIcon; children: ReactNode; title?: string; tone?: BadgeTone; className?: string
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'onClick' | 'children' | 'title' | 'className' | 'type'>) {
  return <button {...rest} type="button" title={title} onClick={onClick}
    className={cn('inline-flex max-w-full items-center gap-1 truncate rounded-full border border-border px-2 py-0.5 text-[10px] outline-none hover:border-primary/60 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-50',
      tone === 'muted' ? 'text-muted-foreground' : TONE[tone], className)}>
    {Icon ? <Icon className="size-2.5 shrink-0" /> : null}{children}
  </button>
}

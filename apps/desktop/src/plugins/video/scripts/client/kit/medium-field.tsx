import { useDraftText } from '~/lib/hooks/use-draft'
import { cn } from '~/lib/utils'
import { useScripts } from '../state/hooks'

/** The longest medium the script keeps (domain/changes.ts). */
const MEDIUM_MAX = 80
export const MEDIUM_HELP = 'How it is rendered: realistic photograph, anime cel illustration… Light, lens and mood belong to Style.'

/** The story's medium, edited in place and saved after a pause and on leaving the field (`story.medium`). */
export function MediumField({ id, className, autoFocus }: { id: string; className?: string; autoFocus?: boolean }) {
  const { session, actions } = useScripts()
  const draft = useDraftText(session?.story?.medium ?? '', (medium) => { void actions.change({ type: 'story', patch: { medium: medium.trim() } }) })
  return <input id={id} aria-label="Medium" autoFocus={autoFocus} maxLength={MEDIUM_MAX} value={draft.value} placeholder="realistic photograph"
    onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur}
    onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur() }}
    className={cn('h-7 w-full rounded-md border border-input bg-background px-2 text-small outline-none placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30 dark:bg-black/25', className)} />
}

/** Whether the script has a medium yet (nothing is drawn until it has). */
export const hasMedium = (medium: string | null | undefined) => Boolean(medium?.trim())

import type { ReactNode } from 'react'
import { cn } from '~/lib/utils'

/**
 * The one labelled field of the app: a label, the control, an optional hint and an optional error line.
 *
 * One look, chosen from the copies: the label is `text-small font-medium` in the foreground colour (seven copies drew it
 * so; the muted `Labelled` and hero-designer labels join it), the hint is the muted `text-[10px]` line the video and
 * H3 fields use, the mark sits at the label's right end (image-inference), and the error is the `text-small
 * text-destructive` alert the dialog forms use. `size="md"` keeps the roomy setup-page look this component always had.
 *
 * Swapping a copy in (call sites move in wave 2b). The label is a real `<label>` only when `htmlFor` is given, so give the
 * control that `id`; without it the label is plain text, which is what the div-based copies did:
 * - `Field` in video scratch agent ui.tsx and h3-settings: `<FormField size="sm" label hint className>`;
 *   they wrapped the control in the `<label>`, so pass `htmlFor` with the control's `id` to keep click-to-focus.
 * - `Labelled` in video scratch ui.tsx: the same, `size="sm"` (its muted 10px label becomes the sm label).
 * - `Field` in image-inference-dialog: `<FormField size="sm" label htmlFor mark>`, `mark` is the inherited dot.
 * - `Field` in board-dialogs and moves-menu, `LibraryField`, `StudioField`: `<FormField size="sm" label>`.
 * - hero-designer prompt-panel and model-studio save-dialog hand-written `<label><span>…</span><Input/></label>`:
 *   `<FormField size="sm" label htmlFor>` around the control; a label beside a switch or box is `inline`.
 * - The 5 existing users pass no `size`, so they stay `md`.
 */
export function FormField({ label, size = 'md', htmlFor, hint, mark, error, inline = false, className, children }: {
  label: string
  /** `sm` is the dense label of panels and dialogs; `md` (default) the roomy label of setup pages. */
  size?: 'sm' | 'md'
  /** The control's `id`; makes the label a real `<label>`. */
  htmlFor?: string
  hint?: string
  /** Shown at the label's right end: an inherited-value dot with its tooltip, or any small marker. */
  mark?: ReactNode
  /** The failure of the field, shown under the control as an alert. */
  error?: string | null
  /** The label beside the control instead of above it. */
  inline?: boolean
  className?: string
  children: ReactNode
}) {
  const small = size === 'sm'
  const labelClass = cn('font-medium', small ? 'text-small' : 'text-base', inline ? 'shrink-0' : 'block')
  const text = htmlFor ? <label htmlFor={htmlFor} className={labelClass}>{label}</label> : <p className={labelClass}>{label}</p>
  const note = hint ? <p className={small ? 'text-[10px] text-muted-foreground' : 'text-sm leading-relaxed text-muted-foreground'}>{hint}</p> : null
  const problem = error ? <p role="alert" className="text-small text-destructive">{error}</p> : null
  const gap = small ? 'space-y-1.5' : 'space-y-2'
  if (inline) return <div className={cn(gap, className)}>
    <div className="flex min-w-0 items-center gap-2">
      {text}
      {mark}
      <div className="min-w-0 flex-1">{children}</div>
    </div>
    {note}
    {problem}
  </div>
  return <div className={cn(gap, className)}>
    {mark ? <div className="flex min-w-0 items-center justify-between gap-2">{text}{mark}</div> : text}
    {children}
    {note}
    {problem}
  </div>
}

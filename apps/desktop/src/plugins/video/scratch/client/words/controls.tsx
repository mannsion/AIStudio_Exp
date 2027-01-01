import { Plus, X } from 'lucide-react'
import { type ReactNode, useRef, useState } from 'react'
import { cn } from '~/lib/utils'
import { timeMark } from '~/lib/video/h3-prompt'
import { useWords, useWordsApi } from './words-context'

/** The flat controls of a row's tabs: no boxes, a hover tint, a 1px ring while they hold the cursor. */
export const SELECT = 'h-5 min-w-0 shrink-0 cursor-pointer rounded-sm bg-transparent px-0.5 text-[11px] text-muted-foreground outline-none hover:bg-muted hover:text-foreground focus:ring-1 focus:ring-ring disabled:cursor-not-allowed disabled:opacity-50'
export const INPUT = 'h-5 min-w-0 shrink-0 rounded-sm bg-transparent px-1 text-[11px] outline-none placeholder:text-muted-foreground/60 hover:bg-muted/50 focus:bg-background focus:ring-1 focus:ring-ring disabled:opacity-50'

/** One line of a tab: its controls in a row, 2px apart. */
export function Line({ children, className, scratch, title }: { children: ReactNode; className?: string; scratch?: string; title?: string }) {
  return <div data-scratch={scratch} title={title} className={cn('flex min-w-0 items-start gap-1 px-1 py-0.5', className)}>{children}</div>
}

/** A small text action ("+ Speaker", "+ Line"). */
export function AddButton({ onClick, disabled, title, children }: { onClick: () => void; disabled?: boolean; title?: string; children: ReactNode }) {
  return <button type="button" onClick={onClick} disabled={disabled} title={title}
    className="inline-flex h-5 shrink-0 items-center gap-0.5 rounded-sm px-1 text-[11px] text-muted-foreground outline-none hover:bg-muted hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-40">
    <Plus className="size-3" />{children}
  </button>
}

/** × at the end of a line. */
export function RemoveButton({ label, onClick, disabled }: { label: string; onClick: () => void; disabled?: boolean }) {
  return <button type="button" aria-label={label} title={label} onClick={onClick} disabled={disabled}
    className="grid size-5 shrink-0 place-items-center rounded-sm text-muted-foreground outline-none hover:bg-destructive/10 hover:text-destructive focus-visible:ring-1 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-40">
    <X className="size-3" />
  </button>
}

/** A time typed as MM:SS.mmm, SS.mmm or seconds; null when it is not one. */
export function parseTime(text: string): number | null {
  const match = text.trim().match(/^(?:(\d+):)?(\d+(?:\.\d*)?|\.\d+)$/)
  if (!match) return null
  const seconds = (match[1] ? Number(match[1]) * 60 : 0) + Number(match[2])
  return Number.isFinite(seconds) ? seconds : null
}

/** A time in MiniMax's MM:SS.mmm, typed in place: Enter or leaving it commits, Escape puts it back. */
export function TimeInput({ label, value, onCommit, readOnly, disabled, title }: { label: string; value: number; onCommit: (seconds: number) => void; readOnly?: boolean; disabled?: boolean; title?: string }) {
  const [draft, setDraft] = useState<string | null>(null)
  const cancelled = useRef(false)
  return <input aria-label={label} title={title} value={draft ?? timeMark(value)} readOnly={readOnly} disabled={disabled} spellCheck={false}
    onFocus={(event) => { if (!readOnly) event.currentTarget.select() }}
    onChange={(event) => setDraft(event.target.value)}
    onBlur={() => {
      const typed = draft
      setDraft(null)
      if (cancelled.current) { cancelled.current = false; return }
      const seconds = typed === null ? null : parseTime(typed)
      if (seconds !== null && seconds !== value) onCommit(seconds)
    }}
    onKeyDown={(event) => {
      if (event.key === 'Enter') { event.preventDefault(); event.currentTarget.blur() }
      else if (event.key === 'Escape') { event.stopPropagation(); cancelled.current = true; event.currentTarget.blur() }
    }}
    className={cn(INPUT, 'w-[72px] font-mono tabular-nums', readOnly && 'text-muted-foreground hover:bg-transparent focus:ring-0')} />
}

/** While the prompt is written by hand the fields are not sent: one line that says so, with the way back. */
export function RawNote() {
  const words = useWords()
  const { update, flush } = useWordsApi()
  if (words.raw === null) return null
  return <div className="flex h-5 items-center gap-1 px-2 text-[11px] text-amber-700 dark:text-amber-300">
    The prompt is written by hand: these fields are not sent.
    <button type="button" onClick={() => { update({ raw: null }); flush() }} className="rounded-sm px-1 underline-offset-2 hover:underline">Back to the fields</button>
  </div>
}

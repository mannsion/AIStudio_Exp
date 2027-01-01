/*
 * NumberBox: a small number field that keeps a local draft while typing and commits once, on blur or Enter,
 * clamped to min/max and snapped to `snap` (or whole numbers with `integer`). Escape puts the stored value back.
 *
 * Replaces the hand-made number inputs that call onChange per keystroke (image-inference dialog, LoRA stack,
 * settings panels, config dialogs, chips) and Scratch's old NumberBox:
 *   <Input type="number" value={v} onChange={(e) => set(Number(e.target.value))} />
 *   becomes
 *   <NumberBox value={v} onCommit={set} min={1} max={64} step={1} ariaLabel="Steps" />
 * The old `label` prop is `ariaLabel`. A null value shows an empty box.
 * `allowEmpty` (onCommit then takes number | null): clearing the field and leaving it commits null. `id` and `autoFocus` go to the
 * input; `onDone` runs after every blur or Enter, committed or not (close an inline editor with it).
 */
import { memo, useCallback, useEffect, useRef, useState } from 'react'
import { numberText, resolveCommit } from '~/lib/number-box'
import { cn } from '~/lib/utils'

type Common = {
  value: number | null
  min?: number
  max?: number
  step?: number
  /** Commits snap to multiples of this. */
  snap?: number
  /** Whole numbers only. */
  integer?: boolean
  /** Shown after the box, e.g. "px" or "s". */
  unit?: string
  ariaLabel: string
  className?: string
  disabled?: boolean
  placeholder?: string
  id?: string
  autoFocus?: boolean
  /** Runs after every blur or Enter, whether or not a value was committed. */
  onDone?: () => void
}

export type NumberBoxProps = (Common & { allowEmpty?: false; onCommit: (value: number) => void })
  | (Common & { allowEmpty: true; onCommit: (value: number | null) => void })

export const NumberBox = memo(function NumberBox({ value, min, max, step = 1, snap, integer, unit, ariaLabel, className, disabled, placeholder, allowEmpty, id, autoFocus, onDone, onCommit }: NumberBoxProps) {
  const [draft, setDraft] = useState(numberText(value))
  const [editing, setEditing] = useState(false)
  // Escape blurs to leave the field; the blur that follows must not commit what was typed
  const cancelled = useRef(false)
  // Follows the stored value except while typing.
  useEffect(() => { if (!editing) setDraft(numberText(value)) }, [value, editing])
  const commit = useCallback(() => {
    setEditing(false)
    if (cancelled.current) { cancelled.current = false; setDraft(numberText(value)); onDone?.(); return }
    const result = resolveCommit(draft, value, { min, max, snap, integer }, allowEmpty)
    if (!result.commit) setDraft(numberText(value))
    else {
      setDraft(numberText(result.value))
      ;(onCommit as (value: number | null) => void)(result.value)
    }
    onDone?.()
  }, [draft, value, min, max, snap, integer, allowEmpty, onCommit, onDone])
  const input = <input type="number" id={id} autoFocus={autoFocus} aria-label={ariaLabel} title={ariaLabel} disabled={disabled} min={min} max={max} step={snap ?? step}
    value={draft} placeholder={placeholder}
    onFocus={() => setEditing(true)}
    onChange={(event) => { setEditing(true); setDraft(event.target.value) }}
    onBlur={commit}
    onKeyDown={(event) => {
      if (event.key === 'Enter') event.currentTarget.blur()
      else if (event.key === 'Escape') { cancelled.current = true; event.currentTarget.blur() }
    }}
    className={cn('h-6 min-w-0 rounded border border-input bg-background px-1.5 text-small tabular-nums outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30 disabled:opacity-50', className)} />
  if (!unit) return input
  return <span className="inline-flex items-center gap-1">{input}<span className="text-small text-muted-foreground">{unit}</span></span>
})

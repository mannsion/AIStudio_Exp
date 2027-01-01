/*
 * InlineName: a name shown as text; double-click (or F2 when focused) turns it into a field.
 * Enter saves, Escape cancels, blur saves. `validate` returns an error text (or null); `onRename` may be async and
 * throw, and the error then shows under the field while it stays open.
 *
 * `allowEmpty` saves an empty name too (onRename gets ''); `placeholder` shows in the field and, when the name is empty, as the text.
 *
 * Replaces the per-list rename inputs and rename dialogs for a single name:
 *   <InlineName value={folder.name} onRename={(name) => api.rename(folder.id, name)} ariaLabel="Folder name" />
 */
import { memo, useCallback, useRef, useState } from 'react'
import { cn } from '~/lib/utils'

export type InlineNameProps = {
  value: string
  onRename: (name: string) => void | Promise<void>
  ariaLabel: string
  className?: string
  validate?: (name: string) => string | null
  /** An empty name is saved (as '') instead of refused. */
  allowEmpty?: boolean
  placeholder?: string
}

export const InlineName = memo(function InlineName({ value, onRename, ariaLabel, className, validate, allowEmpty = false, placeholder }: InlineNameProps) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(value)
  const [error, setError] = useState<string | null>(null)
  const busy = useRef(false)

  const start = useCallback(() => { setDraft(value); setError(null); setEditing(true) }, [value])
  const cancel = useCallback(() => { setEditing(false); setError(null) }, [])
  const save = useCallback(async () => {
    if (busy.current) return
    const name = draft.trim()
    if (name === value) { cancel(); return }
    const problem = !name && !allowEmpty ? 'A name is required.' : !name ? null : validate?.(name) ?? null
    if (problem) { setError(problem); return }
    busy.current = true
    try { await onRename(name); setEditing(false); setError(null) }
    catch (cause) { setError(cause instanceof Error ? cause.message : String(cause)) }
    finally { busy.current = false }
  }, [draft, value, validate, allowEmpty, onRename, cancel])

  if (!editing) {
    return <span tabIndex={0} role="button" aria-label={`${ariaLabel}: ${value}. Double-click or press F2 to rename`} title="Double-click to rename"
      onDoubleClick={start} onKeyDown={(event) => { if (event.key === 'F2') { event.preventDefault(); start() } }}
      className={cn('min-w-0 cursor-text truncate rounded outline-none focus-visible:ring-2 focus-visible:ring-ring/50', className)}>{value || <span className="text-muted-foreground">{placeholder}</span>}</span>
  }
  return <span className="inline-flex min-w-0 flex-col">
    <input autoFocus aria-label={ariaLabel} aria-invalid={error ? true : undefined} placeholder={placeholder} value={draft}
      onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => { setDraft(event.target.value); if (error) setError(null) }}
      onBlur={() => { if (!error) void save(); else cancel() }}
      onKeyDown={(event) => {
        event.stopPropagation()
        if (event.key === 'Enter') { event.preventDefault(); void save() }
        else if (event.key === 'Escape') { event.preventDefault(); cancel() }
      }}
      className={cn('h-6 min-w-0 rounded border border-input bg-background px-1.5 text-small outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30', error && 'border-destructive', className)} />
    {error ? <span role="alert" className="text-[10px] text-destructive">{error}</span> : null}
  </span>
})

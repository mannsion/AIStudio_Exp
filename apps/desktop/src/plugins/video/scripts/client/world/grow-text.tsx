import { useLayoutEffect, useRef } from 'react'
import { useDraftText } from '~/lib/hooks/use-draft'
import { cn } from '~/lib/utils'

/**
 * A text box that grows with its text (no inner scrollbar) and saves as it is typed: after a pause or on blur, never with a Save
 * button. The draft follows the stored value whenever the box is not being edited.
 */
export function GrowText({ value, onCommit, ariaLabel, placeholder, className, minRows = 2 }: {
  value: string
  onCommit: (value: string) => void
  ariaLabel: string
  placeholder?: string
  className?: string
  minRows?: number
}) {
  const draft = useDraftText(value, onCommit)
  const box = useRef<HTMLTextAreaElement>(null)
  // fit the height to the text after every change of the text
  useLayoutEffect(() => {
    const element = box.current
    if (!element) return
    element.style.height = 'auto'
    element.style.height = `${element.scrollHeight}px`
  }, [draft.value])
  return <textarea ref={box} rows={minRows} aria-label={ariaLabel} placeholder={placeholder} value={draft.value}
    onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur}
    className={cn('block w-full resize-none overflow-hidden rounded-md border border-input bg-background px-2 py-1.5 text-ui text-foreground outline-none placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30 dark:bg-black/25', className)} />
}

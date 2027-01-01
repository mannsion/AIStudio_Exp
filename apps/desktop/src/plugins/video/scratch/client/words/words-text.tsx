import { memo, type Ref } from 'react'
import { cn } from '~/lib/utils'
import { useWordsApi } from './words-context'

/**
 * One text of a row's words, flat: a borderless field that is one line and grows to `lines` (then scrolls), transparent until it
 * is hovered or holds the cursor, with an optional 10px label inside its row (`prefix`) instead of one above it; `large` sets it
 * in the reading size (a row's Details). Typing changes the row's live words; leaving the field saves them.
 */
export const WordsText = memo(function WordsText({ label, value, onChange, prefix, placeholder, lines = 2, large, scratch, disabled, title, className, inputRef }: {
  /** What a screen reader calls it. */
  label: string
  value: string
  onChange(value: string): void
  prefix?: string
  placeholder?: string
  lines?: number
  large?: boolean
  scratch?: string
  disabled?: boolean
  title?: string
  className?: string
  inputRef?: Ref<HTMLTextAreaElement>
}) {
  const { flush } = useWordsApi()
  return <label data-scratch={scratch} title={title} className={cn('flex min-w-0 items-start gap-1 rounded-sm px-1 py-0.5 hover:bg-muted/50 focus-within:bg-background focus-within:ring-1 focus-within:ring-ring', disabled && 'opacity-50', className)}>
    {prefix ? <span className={cn('w-16 shrink-0 pt-px text-[10px] text-muted-foreground', large ? 'leading-5' : 'leading-4')}>{prefix}</span> : null}
    <textarea ref={inputRef} aria-label={label} rows={1} value={value} placeholder={placeholder} disabled={disabled} spellCheck
      onChange={(event) => onChange(event.target.value)} onBlur={flush}
      style={{ maxHeight: `${lines}lh` }}
      className={cn('block w-full min-w-0 resize-none overflow-y-auto bg-transparent outline-none [field-sizing:content] placeholder:text-muted-foreground/60 disabled:cursor-not-allowed', large ? 'min-h-5 text-ui leading-5' : 'min-h-4 text-small leading-4')} />
  </label>
})

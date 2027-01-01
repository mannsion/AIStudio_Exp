import type { ClipboardEvent, ComponentProps } from 'react'
import { Input } from '~/components/ui/input'
import { cn } from '~/lib/utils'

/**
 * A field for a password, key or token that no browser treats as a password: a text box whose characters are masked
 * (`-webkit-text-security`, Firefox 114+, Chrome and Safari), so no browser password manager offers to save, fill,
 * suggest or manage anything in AIStudio, and the common password-manager extensions are told to keep out. Masked, it
 * cannot be copied or cut, as a password box cannot; `revealed` shows what was typed.
 */
export function SecretInput({ revealed = false, className, onCopy, onCut, ...props }: Omit<ComponentProps<'input'>, 'type' | 'autoComplete'> & { revealed?: boolean }) {
  const guard = (handler?: (event: ClipboardEvent<HTMLInputElement>) => void) => (event: ClipboardEvent<HTMLInputElement>) => {
    if (!revealed) event.preventDefault()
    handler?.(event)
  }
  return <Input
    {...props}
    type="text"
    autoComplete="off" autoCorrect="off" autoCapitalize="off" spellCheck={false}
    data-1p-ignore="" data-lpignore="true" data-bwignore="" data-form-type="other"
    onCopy={guard(onCopy)} onCut={guard(onCut)}
    className={cn(!revealed && '[-webkit-text-security:disc]', className)}
  />
}

/**
 * Error and notice lines, one look each.
 *  - `ErrorLine variant="inline"`: the small red line under a field or inside a dialog form.
 *  - `ErrorLine variant="banner"`: the bordered strip with an icon and a dismiss; replaces video/scratch `ErrorLine`.
 *  - `ErrorLine variant="page"`: the centred bordered box with Retry that a gallery, board or home page shows when its query
 *    fails; replaces the hand-written `<div role="alert" className="m-8 rounded-lg border …">` (Image › Make session gallery,
 *    image-edit board page, detail session page, hero studio and library, model-studio home page).
 *  - `InfoLine`: a neutral notice (model-studio scope-pages `Notice`, weightroom-frame `FrameMessage`).
 * Pass `message={errorMessage(error)}`; a null or empty message renders nothing. All error variants take role="alert".
 */
import { CircleAlert, X } from 'lucide-react'
import type { ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import { cn } from '~/lib/utils'

export function ErrorLine({ message, onClear, onRetry, retryLabel = 'Retry', variant, className }: {
  message: string | null | undefined
  onClear?: () => void
  onRetry?: () => void
  retryLabel?: string
  variant: 'inline' | 'banner' | 'page'
  className?: string
}) {
  if (!message) return null
  if (variant === 'inline') {
    return <p role="alert" className={cn('text-small text-destructive', className)}>
      {message}
      {onRetry ? <button type="button" onClick={onRetry} className="ml-2 underline underline-offset-2 hover:no-underline">{retryLabel}</button> : null}
    </p>
  }
  if (variant === 'banner') {
    return <div role="alert" className={cn('flex items-start gap-1.5 rounded-md border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-small text-destructive', className)}>
      <CircleAlert className="mt-0.5 size-3.5 shrink-0" />
      <span className="min-w-0 flex-1 break-words">{message}</span>
      {onRetry ? <button type="button" onClick={onRetry} className="shrink-0 underline underline-offset-2 hover:no-underline">{retryLabel}</button> : null}
      {onClear ? <button type="button" aria-label="Dismiss" onClick={onClear} className="shrink-0 opacity-70 hover:opacity-100"><X className="size-3.5" /></button> : null}
    </div>
  }
  return <div role="alert" className={cn('m-8 flex items-center justify-center gap-4 rounded-lg border border-destructive/30 p-6 text-center text-ui text-destructive', className)}>
    <span className="min-w-0 break-words">{message}</span>
    {onRetry ? <Button variant="outline" onClick={onRetry}>{retryLabel}</Button> : null}
  </div>
}

/** A neutral notice: muted text, with an optional icon above it and an action below (centred), or just the line. */
export function InfoLine({ children, icon, action, className }: { children: ReactNode; icon?: ReactNode; action?: ReactNode; className?: string }) {
  return <div className={cn('flex flex-col items-center justify-center gap-3 p-6 text-center text-muted-foreground', className)}>
    {icon}
    <p role="status" className="max-w-md text-ui">{children}</p>
    {action}
  </div>
}

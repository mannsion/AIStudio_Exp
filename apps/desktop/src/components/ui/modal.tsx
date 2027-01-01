import * as Dialog from '@radix-ui/react-dialog'
import { LoaderCircle, X, type LucideIcon } from 'lucide-react'
import type { FormEvent, ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import { cn } from '~/lib/utils'

/**
 * The one dialog frame of the app: one overlay, one header (title, description, close), one scrolling body, one footer.
 * Radix gives focus trapping, Escape and focus return; on open focus goes to the body's first field (or `data-autofocus`).
 *
 *   <Modal open onOpenChange title="New board" description="..." width="md" footer={<>buttons</>}>body</Modal>
 *   <Modal ...><ModalForm onSubmit onCancel submitLabel busy error>fields</ModalForm></Modal>
 *
 * A `ModalForm` anywhere as a direct child of the body supplies its own body and footer (Cancel + submit) and the error line,
 * so give the Modal no `footer`; it is found by CSS (`data-modal-form`), not by element type, so a wrapper component works.
 * ModalForm options: `cancelLabel`, `note` (a footer line at the left), `tone="destructive"` (a red submit), `extra` (more footer buttons).
 * `actions` puts controls in the header, before the close button. Wire a form's save with `useAction` (lib/hooks/use-action.ts): `busy` and `error` go straight in.
 * The body mounts only while the dialog is open (state resets on each open); `mountWhenOpen={false}` keeps it mounted.
 * Widths: sm 24rem, md 32rem (default), lg 44rem, xl 60rem, 2xl 76rem, full (the screen less a margin), all within the screen. `height` (a CSS length) fixes the dialog's
 * height for bodies that lay out their own parts; the body then fills it.
 *
 * Replacing the old frames (call sites move in wave 2b):
 * - video/scratch/client/ui.tsx `Modal`: same props; `width` 'md' (their 32rem),
 *   `description` optional. video/scratch/client/agent/ui.tsx `Modal` (38rem): `width="lg"`.
 * - image-edit `EditDialog` and Make `LibraryDialog`, model-studio `StudioDialog` (children are a form): `<Modal>`
 *   with a `<ModalForm>` child replaces the dialog and its `Form`/`LibraryForm`/`StudioForm`; their `useAction`/`useFormAction`
 *   becomes `useAction`; drop the `{open ? ... : null}` guard (Modal does it).
 * - components/agent-config/shell.tsx `AgentConfigShell`: `<Modal icon={Icon} titleExtra width="lg">`; `scroll={false}`
 *   becomes a `height` plus a child that lays out and scrolls its own parts (set `bodyClassName="p-0"` to take the padding off).
 * - ConfirmDialog is already rebuilt on this.
 */

const WIDTHS = { sm: 'w-[min(24rem,calc(100vw-2rem))]', md: 'w-[min(32rem,calc(100vw-2rem))]', lg: 'w-[min(44rem,calc(100vw-2rem))]', xl: 'w-[min(60rem,calc(100vw-2rem))]',
  '2xl': 'w-[min(76rem,calc(100vw-2rem))]', '2xl-tight': 'w-[min(68rem,calc(100vw-2rem))]', full: 'w-[calc(100vw-2rem)]' } as const

export type ModalWidth = keyof typeof WIDTHS

export interface ModalProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: ReactNode
  description?: ReactNode
  /** A leading icon of the title (agent configuration dialogs). */
  icon?: LucideIcon
  /** Anything after the title text (a badge). */
  titleExtra?: ReactNode
  /** Controls in the header, before the close button. */
  actions?: ReactNode
  width?: ModalWidth
  /** A CSS length; the dialog is that tall (within the screen) and the body fills it. */
  height?: string
  /** The foot of the dialog, right-aligned (buttons). */
  footer?: ReactNode
  /** Replaces the body's padding and scrolling classes, e.g. "p-0 overflow-hidden" for a body that lays itself out. */
  bodyClassName?: string
  /** `true` (default): the body is mounted only while open. `false`: it stays mounted, hidden while closed. */
  mountWhenOpen?: boolean
  children?: ReactNode
}

/** Focus goes to the first field of the body (or the element marked `data-autofocus`), else the dialog's own default. */
function focusFirstField(event: Event) {
  const content = event.currentTarget as HTMLElement | null
  const target = content?.querySelector<HTMLElement>('[data-autofocus], [data-modal-body] input:not([type=hidden]):not([disabled]), [data-modal-body] textarea:not([disabled]), [data-modal-body] select:not([disabled])')
  if (!target) return
  event.preventDefault()
  target.focus()
}

export function Modal({ open, onOpenChange, title, description, icon: Icon, titleExtra, actions, width = 'md', height, footer, bodyClassName, mountWhenOpen = true, children }: ModalProps) {
  const keep = !mountWhenOpen
  const show = open || keep
  return <Dialog.Root open={open} onOpenChange={onOpenChange}>
    <Dialog.Portal forceMount={keep ? true : undefined}>
      <Dialog.Overlay forceMount={keep ? true : undefined} hidden={!open} className="fixed inset-0 z-50 bg-black/50" />
      <Dialog.Content forceMount={keep ? true : undefined} hidden={!open} {...(description ? {} : { 'aria-describedby': undefined })}
        style={height ? { height: `min(${height}, calc(100vh - 3rem))` } : undefined}
        onOpenAutoFocus={focusFirstField}
        className={cn('fixed top-1/2 left-1/2 z-50 flex max-h-[calc(100vh-3rem)] -translate-x-1/2 -translate-y-1/2 flex-col rounded-lg border border-border bg-popover text-popover-foreground shadow-xl outline-none', WIDTHS[width])}>
        <div className="flex shrink-0 items-start gap-3 border-b border-border px-5 py-3">
          <div className="min-w-0 flex-1">
            <Dialog.Title className="flex items-center gap-2 font-serif text-ui font-semibold">
              {Icon ? <Icon className="size-4 shrink-0 text-primary" /> : null}
              <span className="min-w-0 truncate">{title}</span>
              {titleExtra}
            </Dialog.Title>
            {description ? <Dialog.Description className="mt-0.5 text-small text-muted-foreground">{description}</Dialog.Description> : null}
          </div>
          {actions ? <div className="flex shrink-0 items-center gap-1">{actions}</div> : null}
          <Dialog.Close aria-label="Close" className="rounded p-1 text-muted-foreground hover:text-foreground"><X className="size-4" /></Dialog.Close>
        </div>
        {!show || children === undefined || children === null ? null
          // A ModalForm among the direct children brings its own body and footer: no padding here, the form fills the body.
          : <div data-modal-body className={cn('min-h-0 flex-1 has-[>[data-modal-form]]:flex has-[>[data-modal-form]]:flex-col has-[>[data-modal-form]]:overflow-hidden has-[>[data-modal-form]]:p-0', bodyClassName ?? 'space-y-3 overflow-y-auto px-5 py-4')}>{children}</div>}
        {footer ? <div className="flex shrink-0 justify-end gap-2 border-t border-border px-5 py-3">{footer}</div> : null}
      </Dialog.Content>
    </Dialog.Portal>
  </Dialog.Root>
}

/** A dialog's form: its fields, the failure of the last save, and Cancel and the submit button at the foot. */
export function ModalForm({ onSubmit, onCancel, submitLabel, busy, disabled = false, error, cancelLabel = 'Cancel', note, tone = 'default', extra, children }: {
  onSubmit: (event: FormEvent) => void
  onCancel: () => void
  submitLabel: string
  busy: boolean
  disabled?: boolean
  error?: string | null
  /** The text of the cancel button (default "Cancel"). */
  cancelLabel?: string
  /** A line at the left of the footer. */
  note?: ReactNode
  /** `destructive` makes the submit button red. */
  tone?: 'default' | 'destructive'
  /** More footer buttons, before Cancel. */
  extra?: ReactNode
  children: ReactNode
}) {
  return <form data-modal-form onSubmit={onSubmit} className="flex min-h-0 flex-1 flex-col">
    <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-4">
      {children}
      {error ? <p role="alert" className="text-small text-destructive">{error}</p> : null}
    </div>
    <div className="flex shrink-0 items-center justify-end gap-2 border-t border-border px-5 py-3">
      {note ? <div className="mr-auto min-w-0 text-small text-muted-foreground">{note}</div> : null}
      {extra}
      <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onCancel}>{cancelLabel}</Button>
      <Button type="submit" size="sm" variant={tone === 'destructive' ? 'destructive' : 'default'} disabled={busy || disabled}>{busy ? <LoaderCircle className="size-3.5 animate-spin" /> : null}{submitLabel}</Button>
    </div>
  </form>
}

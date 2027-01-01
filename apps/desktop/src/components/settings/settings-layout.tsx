import type { ReactNode } from 'react'
import { cn } from '~/lib/utils'

export function SettingsShell({
  title,
  description,
  aside,
  children,
}: {
  title: string
  description?: string
  aside?: ReactNode
  children: ReactNode
}) {
  return (
    <div className="flex w-full flex-col gap-5">
      <div className="flex items-start gap-3">
        <div className="min-w-0">
          <h1 className="font-serif text-heading font-semibold tracking-tight text-foreground">
            {title}
          </h1>
          {description ? (
            <p className="mt-0.5 text-ui text-muted-foreground">
              {description}
            </p>
          ) : null}
        </div>
        {aside ? <div className="ml-auto shrink-0">{aside}</div> : null}
      </div>
      {children}
    </div>
  )
}

export function SettingsPage({
  title,
  description,
  children,
}: {
  title: string
  description?: string
  children: ReactNode
}) {
  return (
    <SettingsShell title={title} description={description}>
      {children}
    </SettingsShell>
  )
}

export function SettingsGroup({
  title,
  description,
  children,
  className,
}: {
  title: string
  description?: string
  children: ReactNode
  className?: string
}) {
  return (
    <section
      className={cn(
        'flex w-full flex-col overflow-hidden rounded-lg border border-border bg-card',
        className,
      )}
    >
      <header className="border-b border-border px-4 py-3">
        <h2 className="text-ui font-semibold text-card-foreground">{title}</h2>
        {description ? (
          <p className="mt-0.5 text-small text-muted-foreground">
            {description}
          </p>
        ) : null}
      </header>
      <div className="flex flex-col divide-y divide-border">{children}</div>
    </section>
  )
}

export function SettingsRow({
  label,
  description,
  htmlFor,
  children,
  className,
}: {
  label: string
  description?: string
  htmlFor?: string
  children: ReactNode
  className?: string
}) {
  return (
    <div
      className={cn(
        'grid w-full grid-cols-1 items-start gap-2 px-4 py-3',
        'lg:grid-cols-2 lg:items-center lg:gap-6',
        className,
      )}
    >
      <div className="min-w-0">
        {htmlFor ? (
          <label
            htmlFor={htmlFor}
            className="text-ui font-medium text-card-foreground"
          >
            {label}
          </label>
        ) : (
          <span className="text-ui font-medium text-card-foreground">
            {label}
          </span>
        )}
        {description ? (
          <p className="mt-0.5 text-small text-muted-foreground">
            {description}
          </p>
        ) : null}
      </div>
      <div className="min-w-0 w-full">{children}</div>
    </div>
  )
}

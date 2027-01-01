import type { ReactNode } from 'react'
import { cn } from '~/lib/utils'

export type DockPanelProps = {
  title: string
  actions?: ReactNode
  children: ReactNode
  className?: string
}

export function DockPanel({
  title,
  actions,
  children,
  className,
}: DockPanelProps) {
  return (
    <div className={cn('flex h-full min-h-0 flex-col bg-card', className)}>
      <div className='flex h-8 shrink-0 items-center gap-1 border-b border-border px-2'>
        <span className='truncate font-serif text-ui font-semibold text-card-foreground'>
          {title}
        </span>
        <div className='ml-auto flex items-center gap-0.5'>{actions}</div>
      </div>
      <div className='min-h-0 flex-1 overflow-auto'>{children}</div>
    </div>
  )
}

import type { LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'

export function SectionHeader({
  icon: Icon,
  title,
  actions,
  className,
}: {
  icon?: LucideIcon
  title: string
  actions?: ReactNode
  className?: string
}) {
  return (
    <div
      data-section-header
      className={cn('flex h-8 shrink-0 items-center gap-1.5 px-2', className)}
    >
      {Icon ? (
        <Icon className="size-3.5 shrink-0 text-[var(--group,var(--muted-foreground))]" />
      ) : null}
      <span className="min-w-0 truncate text-ui leading-none font-medium text-foreground">
        {title}
      </span>
      {actions ? (
        <div className="ml-auto flex items-center gap-0.5">{actions}</div>
      ) : null}
    </div>
  )
}

export function SectionAction({
  label,
  onClick,
  disabled = false,
  children,
}: {
  label: string
  onClick?: () => void
  disabled?: boolean
  children: ReactNode
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          aria-label={label}
          disabled={disabled}
          onClick={onClick}
          className="size-6 rounded text-muted-foreground hover:bg-sidebar-accent/70 hover:text-foreground"
        >
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent side="bottom">{label}</TooltipContent>
    </Tooltip>
  )
}

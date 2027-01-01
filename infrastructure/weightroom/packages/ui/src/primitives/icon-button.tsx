import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { cn } from '../lib/utils.ts'
import { Button, buttonVariants } from './button.tsx'
import { SimpleTooltip } from './tooltip.tsx'
import type { VariantProps } from 'class-variance-authority'

export type IconButtonProps =
  & ButtonHTMLAttributes<HTMLButtonElement>
  & Pick<VariantProps<typeof buttonVariants>, 'variant'>
  & {
    /** shown as a tooltip and used as `aria-label` when no `aria-label` is given */
    label: string
    size?: 'default' | 'sm'
    icon: ReactNode
  }

export function IconButton({ label, icon, variant = 'ghost', size = 'default', className, ...props }: IconButtonProps) {
  return (
    <SimpleTooltip label={label}>
      <Button
        type="button"
        variant={variant}
        size={size === 'sm' ? 'icon-sm' : 'icon'}
        aria-label={props['aria-label'] ?? label}
        className={cn(className)}
        {...props}
      >
        {icon}
      </Button>
    </SimpleTooltip>
  )
}

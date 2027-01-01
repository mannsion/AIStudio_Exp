import { Slot } from '@radix-ui/react-slot'
import { cva, type VariantProps } from 'class-variance-authority'
import type { ButtonHTMLAttributes } from 'react'
import { cn } from '~/lib/utils'
import { Tip, useInTip } from './tooltip'

const buttonVariants = cva(
  'inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-md text-ui font-medium transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-50 [&_svg]:pointer-events-none [&_svg]:shrink-0',
  {
    variants: {
      variant: {
        default:
          'bg-primary text-primary-foreground hover:bg-primary/90 shadow-xs',
        secondary:
          'bg-secondary text-secondary-foreground hover:bg-secondary/80',
        outline:
          'border border-border bg-background hover:bg-accent hover:text-accent-foreground',
        ghost: 'hover:bg-accent hover:text-accent-foreground',
        destructive:
          'bg-destructive text-white hover:bg-destructive/90 shadow-xs',
        link: 'text-primary underline-offset-4 hover:underline',
      },
      size: {
        default: 'h-8 px-3',
        sm: 'h-7 rounded-md px-2.5 text-ui',
        xs: 'h-6 rounded px-2 text-small',
        lg: 'h-9 px-4',
        icon: 'size-8',
        'icon-sm': 'size-7',
      },
    },
    defaultVariants: {
      variant: 'default',
      size: 'default',
    },
  },
)

export type ButtonProps =
  & ButtonHTMLAttributes<HTMLButtonElement>
  & VariantProps<typeof buttonVariants>
  & {
    asChild?: boolean
  }

/**
 * A button. An icon button (size `icon` or `icon-sm`) shows its name as a tooltip on hover — its `aria-label`, else its
 * `title` — unless a Tip around it already does: nobody has to know what an icon means.
 */
export function Button({
  className,
  variant,
  size,
  asChild = false,
  ...props
}: ButtonProps) {
  const inTip = useInTip()
  const Comp = asChild ? Slot : 'button'
  const named = (size === 'icon' || size === 'icon-sm') && !inTip ? props['aria-label'] ?? (typeof props.title === 'string' ? props.title : undefined) : undefined
  const element = <Comp className={cn(buttonVariants({ variant, size }), className)} {...props} title={named ? undefined : props.title} />
  return named ? <Tip label={named}>{element}</Tip> : element
}

export { buttonVariants }

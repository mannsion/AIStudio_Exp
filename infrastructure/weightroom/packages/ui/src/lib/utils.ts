import { type ClassValue, clsx } from 'clsx'
import { extendTailwindMerge } from 'tailwind-merge'

/**
 * `text-ui`/`text-small`/`text-micro` are font-size utilities (see `theme.css`), not
 * color classes — tailwind-merge must know that or it drops a real color class
 * (`text-primary-foreground`) on the same element as one of these.
 */
const twMerge = extendTailwindMerge({
  extend: { classGroups: { 'font-size': [{ text: ['ui', 'small', 'micro'] }] } },
})

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

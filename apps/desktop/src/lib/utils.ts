import { type ClassValue, clsx } from 'clsx'
import { extendTailwindMerge } from 'tailwind-merge'

/**
 * The app's own type-scale utilities (styles/app.css: text-ui, text-small, …)
 * are font sizes. Without registering them, tailwind-merge reads them as text
 * colours and drops real colours such as `text-primary-foreground` from the
 * same element.
 */
const twMerge = extendTailwindMerge({
  extend: { classGroups: { 'font-size': [{ text: ['ui', 'tree', 'small', 'heading'] }] } },
})

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

/** A size in bytes as people read it: "9.4 GB", "231 MB", "12 KB" — in 1024s, as `df -h`, file managers and Weightroom show sizes. */
export function formatBytes(bytes: number) {
  if (bytes >= 1024 ** 4) return `${(bytes / 1024 ** 4).toFixed(2)} TB`
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`
  if (bytes >= 1024 ** 2) return `${Math.round(bytes / 1024 ** 2)} MB`
  return `${Math.max(0, Math.round(bytes / 1024))} KB`
}

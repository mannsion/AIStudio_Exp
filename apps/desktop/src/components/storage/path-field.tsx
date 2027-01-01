import { Check, Copy } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { useRememberedBool } from '~/store/app-store'
import { cn } from '~/lib/utils'

/** Copies a path to the clipboard; the icon confirms briefly. */
export function CopyPathButton({ path, label = 'Copy path', className }: { path: string; label?: string; className?: string }) {
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    if (!copied) return
    const timer = setTimeout(() => setCopied(false), 1500)
    return () => clearTimeout(timer)
  }, [copied])
  return <Button type="button" variant="ghost" size="icon-sm" aria-label={label} title={label} className={className}
    onClick={() => { void navigator.clipboard?.writeText(path).then(() => setCopied(true)).catch(() => {}) }}>
    {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
  </Button>
}

/** An absolute-path text field (the browser has no folder picker); `placeholder` shows the effective default. */
export function PathInput({ value, onChange, placeholder, label, invalid, className }: {
  value: string
  onChange: (value: string) => void
  placeholder: string
  label: string
  invalid?: boolean
  className?: string
}) {
  return <Input aria-label={label} aria-invalid={invalid || undefined} spellCheck={false} value={value} placeholder={placeholder}
    onChange={(event) => onChange(event.target.value)} className={cn('font-mono text-small', invalid && 'border-destructive', className)} />
}

/** An open/closed flag that survives reloads, kept with the app's remembered view state. */
export function useRememberedFlag(key: string, initial: boolean) {
  return useRememberedBool(key, initial)
}

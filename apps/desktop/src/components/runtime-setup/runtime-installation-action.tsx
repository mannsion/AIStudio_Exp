import { LoaderCircle } from 'lucide-react'
import { Button } from '~/components/ui/button'
import type { RuntimeInstallation } from '~/hooks/use-runtime-installation'
import { ErrorLine } from '~/components/ui/alert'
import { duration } from '~/lib/format'

export function RuntimeInstallationAction({ installation, disabled, ready }: { installation: RuntimeInstallation; disabled: boolean; ready: boolean }) {
  return <div className="space-y-4">
    <ErrorLine variant="inline" message={installation.error} />
    {installation.message ? <p role="status" className="flex flex-wrap items-center gap-2 text-base leading-relaxed text-muted-foreground">{installation.active ? <LoaderCircle className="size-4 shrink-0 animate-spin" /> : null}{installation.message}{installation.elapsedMs !== null && (installation.active || installation.paused) ? <span className="text-sm tabular-nums">{duration(installation.elapsedMs)} elapsed</span> : null}</p> : null}
    <Button className="h-11 px-5 text-base disabled:bg-muted disabled:text-muted-foreground disabled:opacity-100" disabled={disabled || installation.active || installation.paused || ready} onClick={() => void installation.start()}>{installation.active ? <LoaderCircle className="size-4 animate-spin" /> : null}{installation.label}</Button>
  </div>
}

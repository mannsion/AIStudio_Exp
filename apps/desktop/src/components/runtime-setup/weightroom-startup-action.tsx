import { ArrowRight, Check, LoaderCircle } from 'lucide-react'
import { Button } from '~/components/ui/button'
import type { WeightroomStartup } from '~/hooks/use-weightroom-startup'
import { ErrorLine } from '~/components/ui/alert'

/** A ready library continues setup; only an explicit configuration change can restart it. */
export function WeightroomStartupAction({ startup, disabled, canContinue, onContinue }: {
  startup: WeightroomStartup
  disabled: boolean
  canContinue: boolean
  onContinue(): void
}) {
  const elapsed = startup.elapsedMs === null ? null : Math.max(0, Math.floor(startup.elapsedMs / 1000))
  const duration = elapsed === null ? null : elapsed < 60 ? `${elapsed}s` : `${Math.floor(elapsed / 60)}m ${elapsed % 60}s`
  return <div className="space-y-4">
    <ErrorLine variant="inline" message={startup.error} />
    {startup.message ? <p role="status" className="flex flex-wrap items-center gap-2 text-base leading-relaxed text-muted-foreground">{startup.active ? <LoaderCircle className="size-4 shrink-0 animate-spin" /> : startup.ready ? <Check className="size-5 shrink-0 text-primary" /> : null}{startup.message}{duration ? <span className="text-sm tabular-nums">{duration} elapsed</span> : null}</p> : null}
    <Button className="h-11 px-5 text-base disabled:bg-muted disabled:text-muted-foreground disabled:opacity-100" disabled={disabled || startup.active || (startup.ready && !canContinue)} onClick={() => { if (startup.ready) onContinue(); else void startup.start() }}>
      {startup.active ? <LoaderCircle className="size-4 animate-spin" /> : null}{startup.label}{startup.ready ? <ArrowRight className="size-4" /> : null}
    </Button>
  </div>
}

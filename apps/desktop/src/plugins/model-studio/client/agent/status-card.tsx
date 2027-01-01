import { Bot, Check, Circle, LoaderCircle, Minus } from 'lucide-react'
import type { ForgeStatus } from '../../contracts/types'

const STATE_LABEL = { todo: 'To do', doing: 'Doing', done: 'Done', skipped: 'Skipped' } as const

/** The top of the agent dock: Bit's goal, its checklist (set by the `status` tool; it stays when the turn ends), the current
 * action line (mirrors the bubble) and the explore and hunt tasks' progress ("trial 6 of 24", "renders 14 of 40"). */
export function StatusCard({ status, progress = [], line = null, running = false }: { status: ForgeStatus | null; progress?: string[]; line?: string | null; running?: boolean }) {
  if (!status && !progress.length && !line) return null
  return <section aria-label="Bit's status" className="space-y-1.5 border-b border-border bg-muted/40 px-3 py-2 text-small">
    <p className="flex items-center gap-1.5 font-medium"><Bot className="size-3.5 shrink-0 text-primary" />
      <span className="min-w-0 truncate">{status ? <>{status.steps.length && status.steps.every((step) => step.state === 'done' || step.state === 'skipped') ? 'Bit finished: ' : 'Bit is working towards: '}<span className="text-primary">{status.goal}</span></> : 'Bit'}</span></p>
    {status?.steps.length ? <ul className="space-y-0.5">
      {status.steps.map((step, index) => <li key={index} className="flex items-start gap-1.5" data-state={step.state}>
        <span className="mt-0.5 shrink-0" title={STATE_LABEL[step.state]} aria-label={STATE_LABEL[step.state]}>
          {step.state === 'done' ? <Check className="size-3 text-primary" /> : step.state === 'doing' ? <LoaderCircle className={`size-3 text-primary ${running ? 'animate-spin' : ''}`} />
            : step.state === 'skipped' ? <Minus className="size-3 text-muted-foreground" /> : <Circle className="size-3 text-muted-foreground" />}
        </span>
        <span className={step.state === 'done' ? 'text-muted-foreground' : step.state === 'skipped' ? 'text-muted-foreground line-through' : step.state === 'doing' ? 'font-medium' : ''}>{step.text}</span>
      </li>)}
    </ul> : null}
    {line ? <p className="truncate text-muted-foreground" role="status">{line}</p> : null}
    {progress.length ? <p className="flex flex-wrap gap-x-3 text-[11px] text-muted-foreground">{progress.map((item) => <span key={item}>{item}</span>)}</p> : null}
  </section>
}

import { Check, CircleAlert, LoaderCircle, Trash2 } from 'lucide-react'
import { useRef, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Modal } from '~/components/ui/modal'
import { Progress } from '~/components/ui/progress'
import { removeDiskItem } from '~/lib/disk-use/api'
import { freedTotal } from '~/lib/disk-use/plan'
import type { RemovalItem } from '~/lib/disk-use/types'
import { plural } from '~/lib/format'
import { formatBytes } from '~/lib/utils'

type Step = { state: 'waiting' | 'running' | 'ok' | 'failed'; freed: number; note: string | null; error: string | null }
const waiting: Step = { state: 'waiting', freed: 0, note: null, error: null }

/**
 * The one removal flow: the items chosen are listed with what each frees, confirmed once, removed one at a time with each item's
 * state live, and finished with the bytes freed and every failure. Nothing is removed before the confirm button.
 */
export function RemovalDialog({ items, onClose }: { items: RemovalItem[]; onClose: (removed: string[]) => void }) {
  const [phase, setPhase] = useState<'confirm' | 'running' | 'done'>('confirm')
  const [steps, setSteps] = useState<Record<string, Step>>({})
  const [sure, setSure] = useState(false)
  const removed = useRef<string[]>([])
  const warned = items.filter((item) => item.warning)
  const step = (key: string) => steps[key] ?? waiting
  const doneCount = items.filter((item) => ['ok', 'failed'].includes(step(item.key).state)).length
  const freedNow = items.reduce((sum, item) => sum + (step(item.key).state === 'ok' ? step(item.key).freed : 0), 0)
  const failed = items.filter((item) => step(item.key).state === 'failed')

  async function run() {
    setPhase('running')
    for (const item of items) {
      setSteps((current) => ({ ...current, [item.key]: { ...waiting, state: 'running' } }))
      let next: Step
      try {
        const result = await removeDiskItem({ data: { target: item.target } })
        next = result.ok ? { state: 'ok', freed: result.freed, note: result.note, error: null } : { state: 'failed', freed: 0, note: null, error: result.error }
        if (result.ok) removed.current.push(item.key)
      } catch (cause) {
        next = { state: 'failed', freed: 0, note: null, error: cause instanceof Error ? cause.message : 'The removal failed.' }
      }
      setSteps((current) => ({ ...current, [item.key]: next }))
    }
    setPhase('done')
  }

  const busy = phase === 'running'
  return <Modal open onOpenChange={(open) => { if (!open && !busy) onClose(removed.current) }} width="lg" icon={Trash2}
    title={phase === 'done' ? 'Removal finished' : `Remove ${plural(items.length, 'item')}?`}
    description={phase === 'confirm' ? `Frees about ${formatBytes(freedTotal(items))}. This cannot be undone.` : phase === 'running' ? `Removing ${doneCount + 1 > items.length ? items.length : doneCount + 1} of ${items.length}…` : `${formatBytes(freedNow)} freed${failed.length ? `, ${plural(failed.length, 'item')} failed` : ''}.`}
    footer={phase === 'confirm' ? <>
      <Button variant="outline" size="sm" onClick={() => onClose([])}>Cancel</Button>
      <Button variant="destructive" size="sm" disabled={warned.length > 0 && !sure} onClick={() => void run()}>Remove {plural(items.length, 'item')}</Button>
    </> : <Button size="sm" disabled={busy} onClick={() => onClose(removed.current)}>Close</Button>}>
    {phase === 'running' ? <Progress size="sm" fraction={items.length ? doneCount / items.length : 0} label="Removal progress" /> : null}
    <ul className="divide-y divide-border rounded-md border border-border">
      {items.map((item) => {
        const current = step(item.key)
        return <li key={item.key} className="flex items-start gap-2 px-3 py-2 text-small">
          <span className="mt-0.5 shrink-0">
            {current.state === 'running' ? <LoaderCircle className="size-3.5 animate-spin text-primary" /> : current.state === 'ok' ? <Check className="size-3.5 text-emerald-500" /> : current.state === 'failed' ? <CircleAlert className="size-3.5 text-destructive" /> : <span className="block size-3.5 rounded-full border border-border" />}
          </span>
          <span className="min-w-0 flex-1">
            <span className="block truncate font-medium text-foreground" title={item.label}>{item.label}</span>
            {item.detail ? <span className="block truncate text-muted-foreground" title={item.detail}>{item.detail}</span> : null}
            {item.warning ? <span className="block text-amber-600 dark:text-amber-400">{item.warning}</span> : null}
            {current.error ? <span role="alert" className="block text-destructive">{current.error}</span> : null}
            {current.note ? <span className="block text-muted-foreground">{current.note}</span> : null}
          </span>
          <span className="shrink-0 tabular-nums text-muted-foreground">{current.state === 'ok' ? `${formatBytes(current.freed)} freed` : current.state === 'failed' ? 'kept' : formatBytes(item.freed)}</span>
        </li>
      })}
    </ul>
    {phase === 'confirm' && warned.length ? <label className="flex items-start gap-2 text-small"><input type="checkbox" className="mt-0.5 accent-primary" checked={sure} onChange={(event) => setSure(event.target.checked)} />I know {plural(warned.length, 'item')} above {warned.length === 1 ? 'is' : 'are'} marked with a warning, and want {warned.length === 1 ? 'it' : 'them'} deleted for good.</label> : null}
    {phase === 'done' && failed.length ? <p className="text-small text-muted-foreground">Failed items are still on disk. Measure again to see how things stand.</p> : null}
  </Modal>
}

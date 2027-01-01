import { CheckCircle2, Lock, TriangleAlert, XCircle } from 'lucide-react'
import { useState } from 'react'
import type { RemovalPlan } from '../../../core/src/storage.ts'
import type { Job } from '../../../core/src/types.ts'
import { formatBytes, formatPercent } from '../lib/format.ts'
import { linkPath } from '../lib/storage.ts'
import { Badge } from '../primitives/badge.tsx'
import { Button } from '../primitives/button.tsx'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '../primitives/dialog.tsx'
import { Progress } from '../primitives/progress.tsx'
import { Spinner } from '../primitives/spinner.tsx'

export type RemovalDialogProps = {
  open: boolean
  onClose: () => void
  /** the plan for exactly what is about to be removed; undefined while it loads */
  plan: RemovalPlan | undefined
  error?: string
  starting: boolean
  startError?: string
  onConfirm: (force: boolean) => void
}

/** The last look before anything is deleted: every item, what it frees, what uses it; pinned ones need their own tick. */
export function RemovalDialog({ open, onClose, plan, error, starting, startError, onConfirm }: RemovalDialogProps) {
  const [force, setForce] = useState(false)
  const pinnedItems = plan?.items.filter((item) => item.pinned) ?? []
  const count = (plan?.items.length ?? 0) + (plan?.leftovers.length ?? 0)
  const blocked = pinnedItems.length > 0 && !force
  const keeps = plan?.items.reduce((sum, item) => sum + item.keeps, 0) ?? 0
  return (
    <Dialog open={open} onOpenChange={(next) => { if (!next && !starting) { setForce(false); onClose() } }}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>Remove {plan ? `${count} item${count === 1 ? '' : 's'}` : 'items'} from the library?</DialogTitle>
          <DialogDescription>The files are deleted from disk. This cannot be undone; a model can only come back by downloading it again.</DialogDescription>
        </DialogHeader>
        {!plan && !error && <div className="flex items-center gap-2 py-6 text-small text-muted-foreground"><Spinner className="size-4" />Working out what this frees…</div>}
        {error && <p className="rounded-md border border-destructive/40 bg-destructive/5 p-3 text-small text-destructive">{error}</p>}
        {plan && (
          <>
            {pinnedItems.length > 0 && (
              <div role="alert" className="flex flex-col gap-2 rounded-md border border-destructive/50 bg-destructive/10 p-3 text-small">
                <p className="flex items-center gap-1.5 font-medium text-destructive"><TriangleAlert className="size-4" />{pinnedItems.length} pinned model{pinnedItems.length === 1 ? '' : 's'}: AIStudio needs {pinnedItems.length === 1 ? 'it' : 'them'} to run</p>
                <ul className="list-disc pl-5">{pinnedItems.map((item) => <li key={item.id}>{item.name}{item.version ? ` ${item.version}` : ''} <span className="text-muted-foreground">({item.uses.filter((use) => use.pinned).map((use) => use.by).join(', ')})</span></li>)}</ul>
                <label className="flex items-start gap-2 text-ui">
                  <input type="checkbox" checked={force} onChange={(event) => setForce(event.target.checked)} className="mt-0.5 size-4 accent-destructive" />
                  <span>Remove pinned models anyway — AIStudio will download them again when a run needs them</span>
                </label>
              </div>
            )}
            <ul className="max-h-[40vh] divide-y divide-border overflow-y-auto rounded-md border border-border">
              {plan.items.map((item) => (
                <li key={item.id} className="flex flex-col gap-0.5 px-3 py-2 text-small">
                  <div className="flex items-baseline justify-between gap-3">
                    <span className="min-w-0 truncate text-ui font-medium">{item.name}{item.version && <span className="ml-1.5 font-normal text-muted-foreground">{item.version}</span>}</span>
                    <span className="shrink-0 tabular-nums">frees {formatBytes(item.frees)}</span>
                  </div>
                  {item.copies.length > 0 && <div className="text-muted-foreground">Its converted cop{item.copies.length === 1 ? 'y goes' : 'ies go'} with it: {item.copies.map((copy) => copy.name).join(', ')}</div>}
                  {item.keeps > 0 && <div className="text-muted-foreground">{formatBytes(item.keeps)} of shared files stay: a model you are keeping still uses them.</div>}
                  {item.links.length > 0 && <div className="truncate font-mono text-[11px] text-muted-foreground" title={item.links.map(linkPath).join('\n')}>Disappears from {item.links.map(linkPath).join(', ')}</div>}
                  {item.uses.length > 0 && (
                    <div className="flex flex-wrap gap-1">
                      {item.uses.map((use, index) => <Badge key={index} variant={use.pinned ? 'destructive' : 'muted'}>{use.pinned && <Lock />}{use.pinned ? `Pinned · ${use.by}` : `Used by ${use.by}`}</Badge>)}
                    </div>
                  )}
                </li>
              ))}
              {plan.leftovers.map((item) => (
                <li key={item.path} className="flex items-baseline justify-between gap-3 px-3 py-2 text-small">
                  <span className="min-w-0 truncate font-mono" title={item.path}>{item.path}</span>
                  <span className="shrink-0 tabular-nums">frees {formatBytes(item.bytes)}</span>
                </li>
              ))}
            </ul>
            {plan.items.some((item) => item.copies.length > 0) && <p className="text-small text-muted-foreground">Converted copies are caches: AIStudio makes one again when an engine needs it, which costs conversion time and no download.</p>}
            {plan.unknown.length > 0 && <p className="text-small text-muted-foreground">{plan.unknown.length} selected model{plan.unknown.length === 1 ? ' is' : 's are'} already gone and will be skipped.</p>}
            <p className="text-ui">Total freed: <span className="font-semibold">{formatBytes(plan.frees)}</span>{keeps > 0 && <span className="text-muted-foreground"> · {formatBytes(keeps)} of shared files stay</span>}</p>
          </>
        )}
        {startError && <p className="rounded-md border border-destructive/40 bg-destructive/5 p-3 text-small text-destructive">{startError}</p>}
        <DialogFooter>
          <Button variant="outline" onClick={() => { setForce(false); onClose() }} disabled={starting}>Cancel</Button>
          <Button variant="destructive" disabled={!plan || count === 0 || blocked || starting} onClick={() => { onConfirm(force); setForce(false) }}>
            {starting && <Spinner className="size-4" />}Remove {count} item{count === 1 ? '' : 's'} · free {formatBytes(plan?.frees ?? 0)}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

/** Follows a removal job live: which item of how many, what it is on, the bytes freed so far, then the result. */
export function RemovalProgress({ job, onDismiss }: { job: Job; onDismiss: () => void }) {
  const { progress } = job
  const total = progress.filesTotal
  const finished = job.state === 'done' || job.state === 'failed' || job.state === 'cancelled'
  const position = total ? Math.min(total, progress.filesDone + (finished ? 0 : 1)) : progress.filesDone
  const messages = [job.error, progress.message].filter((text): text is string => Boolean(text))
  return (
    <section aria-live="polite" className="flex flex-col gap-2 rounded-lg border border-border bg-card p-3">
      <div className="flex items-center gap-2">
        {job.state === 'done' ? <CheckCircle2 className="size-4 text-emerald-600" /> : finished ? <XCircle className="size-4 text-destructive" /> : <Spinner className="size-4" />}
        <h3 className="text-ui font-medium">
          {job.state === 'done' ? `Removed ${progress.filesDone} item${progress.filesDone === 1 ? '' : 's'} · freed ${formatBytes(progress.bytesDone)}`
            : job.state === 'failed' ? `Removal stopped after ${progress.filesDone}${total ? ` of ${total}` : ''} · freed ${formatBytes(progress.bytesDone)}`
            : job.state === 'cancelled' ? `Removal cancelled after ${progress.filesDone} · freed ${formatBytes(progress.bytesDone)}`
            : job.state === 'queued' ? 'Removal waiting to start…'
            : `Removing item ${position}${total ? ` of ${total}` : ''}`}
        </h3>
        {finished && <Button variant="ghost" size="xs" className="ml-auto" onClick={onDismiss}>Dismiss</Button>}
      </div>
      {!finished && (
        <>
          <Progress value={total ? formatPercent(progress.filesDone, total) : null} />
          <p className="text-small text-muted-foreground">{progress.current ? <>Now: <span className="text-foreground">{progress.current}</span> · </> : null}{formatBytes(progress.bytesDone)} freed so far</p>
        </>
      )}
      {messages.length > 0 && <p className="whitespace-pre-wrap rounded-md border border-destructive/40 bg-destructive/5 p-2 text-small text-destructive">{messages.join('\n')}</p>}
    </section>
  )
}

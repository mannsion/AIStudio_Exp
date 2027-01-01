import { useQueryClient } from '@tanstack/react-query'
import { Eraser, FileInput, FileOutput, GitFork, Hammer, Pencil, Save, Trash2 } from 'lucide-react'
import { type ReactNode, useState } from 'react'
import { Badge, StatusBadge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Progress } from '~/components/ui/progress'
import { useAction } from '~/lib/hooks/use-action'
import { ago, plural } from '~/lib/format'
import { cn, formatBytes } from '~/lib/utils'
import type { MergeCandidate } from '~/plugins/model-studio/contracts/merge'
import { recipeSummary } from '~/plugins/model-studio/domain/merge/recipe'
import { deleteMergeCandidate, dropMergeCandidates, forkMergeCandidate, mergeRenderUrl, renameMergeCandidate, type MergeExperimentView } from './api'
import { ExportDialog } from './export-dialog'
import { refreshMerge } from './hooks'
import { LineageTree } from './lineage-tree'
import { RecipeDiff } from './recipe-diff'
import { MergeSaveDialog } from './save-dialog'

const TONES = { queued: 'muted', merging: 'accent', ready: 'good', failed: 'bad', cancelled: 'muted' } as const

function RenameDialog({ candidate, onSubmit, onClose }: { candidate: MergeCandidate; onSubmit: (name: string) => Promise<unknown>; onClose: () => void }) {
  const { run, busy, error } = useAction()
  const [name, setName] = useState(candidate.name)
  const valid = name.trim().length > 0
  return <Modal open onOpenChange={(open) => { if (!open) onClose() }} title="Rename candidate" width="sm">
    <ModalForm submitLabel="Rename" busy={busy} disabled={!valid} error={error} onCancel={onClose}
      onSubmit={(event) => { event.preventDefault(); if (valid) void run(async () => { await onSubmit(name.trim()); onClose() }) }}>
      <Input value={name} autoFocus onChange={(event) => setName(event.target.value)} maxLength={200} aria-label="Candidate name" onFocus={(event) => event.currentTarget.select()} />
    </ModalForm>
  </Modal>
}

function Stat({ label, children }: { label: string; children: ReactNode }) {
  return <div className="rounded-md border border-border bg-muted/20 px-2.5 py-1.5"><dt className="text-[10px] text-muted-foreground">{label}</dt><dd className="text-small font-medium tabular-nums">{children}</dd></div>
}

function Detail({ view, candidate, inRam, onLoad, onFork, onDrop, onSave, onExport, onRename, onDelete, busy }: {
  view: MergeExperimentView
  candidate: MergeCandidate
  inRam: boolean
  onLoad: () => void; onFork: () => void; onDrop: () => void; onSave: () => void; onExport: () => void; onRename: () => void; onDelete: () => void
  busy: boolean
}) {
  const { experiment, renders } = view
  const report = candidate.report
  const active = candidate.status === 'queued' || candidate.status === 'merging'
  const parent = candidate.parent ? experiment.candidates.find((item) => item.id === candidate.parent) : null
  const mine = renders.filter((render) => render.column.kind === 'candidate' && render.column.id === candidate.id && render.status === 'complete')
  const summary = recipeSummary(candidate.recipe, experiment.sources)
  return <section aria-label="Candidate" className="space-y-3" data-merge={`candidate:${candidate.id}`}>
    <div className="flex flex-wrap items-center gap-2">
      <h3 className="min-w-0 truncate font-serif text-ui font-semibold" title={candidate.name}>{candidate.name}</h3>
      <StatusBadge state={candidate.status} tones={TONES} />
      <Badge>{candidate.origin ?? 'manual'}</Badge>
      {candidate.saved ? <Badge tone="good" title={candidate.saved.records.map((item) => item.name).join(', ')}>saved · {plural(candidate.saved.records.length, 'file')}</Badge> : null}
      {inRam ? <Badge tone="accent">in RAM</Badge> : candidate.status === 'ready' ? <Badge title="Merged again from its recipe the next time it is used.">not in RAM</Badge> : null}
      <span className="text-small text-muted-foreground">{ago(candidate.createdAt)}{parent ? ` · from ${parent.name}` : ''}</span>
    </div>
    <div className="flex flex-wrap gap-1.5">
      <Button size="sm" onClick={onLoad} disabled={busy}><Hammer className="size-3.5" />Load in Build</Button>
      <Button size="sm" variant="outline" onClick={onFork} disabled={busy}><GitFork className="size-3.5" />Fork</Button>
      <Button size="sm" variant="outline" onClick={onSave} disabled={candidate.status !== 'ready'}><Save className="size-3.5" />Save…</Button>
      <Button size="sm" variant="outline" onClick={onExport}><FileOutput className="size-3.5" />Export…</Button>
      <Button size="sm" variant="ghost" onClick={onRename}><Pencil className="size-3.5" />Rename</Button>
      <Button size="sm" variant="ghost" onClick={onDrop} disabled={!inRam || busy}><Eraser className="size-3.5" />Drop from RAM</Button>
      <Button size="sm" variant="ghost" className="text-destructive hover:text-destructive" onClick={onDelete}><Trash2 className="size-3.5" />Delete</Button>
    </div>
    <p className="rounded-lg border border-border bg-card/50 p-2.5 font-mono text-[11px] leading-relaxed" title={summary}>{summary}</p>
    {active ? <Progress fraction={candidate.status === 'merging' && candidate.progress && candidate.progress.max > 0 ? candidate.progress.value / candidate.progress.max : null} size="sm" label={candidate.progress?.stage ?? 'Merging'} /> : null}
    {candidate.error ? <p role="alert" className="text-small text-destructive">{candidate.error}</p> : null}
    <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4">
      <Stat label="Score">{candidate.score != null ? candidate.score.toFixed(2) : '–'}</Stat>
      <Stat label="Merge time">{report ? `${Math.round(report.seconds)} s` : '–'}</Stat>
      <Stat label="Size">{report ? formatBytes(report.bytes) : '–'}</Stat>
      <Stat label="Tensors">{report ? `${report.merged} merged · ${report.copied} copied` : '–'}</Stat>
    </dl>
    {report?.dequantized.length ? <p className="text-small text-muted-foreground">Dequantized on the fly: {report.dequantized.map((item) => `${item.source} (${item.format}, ${plural(item.layers, 'layer')})`).join(', ')}.</p> : null}
    {report?.warnings.length ? <ul className="space-y-0.5 rounded-md border border-amber-500/30 bg-amber-500/5 p-2 text-[11px] text-amber-700 dark:text-amber-300">{report.warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul> : null}
    {candidate.note ? <p className="text-small text-muted-foreground">{candidate.note}</p> : null}
    {mine.length ? <ul className="flex gap-2 overflow-x-auto pb-1" aria-label="Renders">
      {mine.slice(0, 12).map((render) => <li key={render.id} className="size-20 shrink-0 overflow-hidden rounded-md border border-border bg-muted"><img src={mergeRenderUrl(experiment.id, render.id, 160)} alt={render.prompt} title={render.prompt} loading="lazy" className="size-full object-cover" /></li>)}
    </ul> : null}
  </section>
}

/**
 * Candidates: the lineage tree of everything merged in the experiment (forks, sweeps, plot cells, optimizer trials hang under
 * the candidate they came from). Click a candidate for its recipe, report and actions; Ctrl/⌘ or Shift click a second one for the
 * difference between their recipes. Import brings a recipe in from text.
 */
export function CandidatesTab({ view, onOpenBuild }: { view: MergeExperimentView; onOpenBuild: () => void }) {
  const { experiment, residency } = view
  const queryClient = useQueryClient()
  const { run, busy, error } = useAction()
  const [picked, setPicked] = useState<string[]>([])
  const [saving, setSaving] = useState<MergeCandidate | null>(null)
  const [exporting, setExporting] = useState<MergeCandidate | 'import' | null>(null)
  const [renaming, setRenaming] = useState<MergeCandidate | null>(null)
  const [deleting, setDeleting] = useState<MergeCandidate | null>(null)

  const known = new Set(experiment.candidates.map((candidate) => candidate.id))
  const fallback = experiment.view.candidate && known.has(experiment.view.candidate) ? experiment.view.candidate : experiment.candidates[experiment.candidates.length - 1]?.id
  const selection = picked.filter((id) => known.has(id))
  const ids = selection.length ? selection : fallback ? [fallback] : []
  const first = experiment.candidates.find((candidate) => candidate.id === ids[0]) ?? null
  const second = ids[1] ? experiment.candidates.find((candidate) => candidate.id === ids[1]) ?? null : null
  const inRam = new Set(residency.entries.filter((entry) => entry.experiment === experiment.id && entry.candidate).map((entry) => entry.candidate!))
  const best = experiment.optimizations?.findLast((optimization) => optimization.best)?.best ?? null

  const select = (id: string, additive: boolean) => setPicked((current) => {
    const base = current.filter((item) => known.has(item))
    if (!additive) return [id]
    const without = base.filter((item) => item !== id)
    return without.length === base.length ? [...base.slice(-1), id] : without
  })
  const fork = (candidate: MergeCandidate) => run(async () => { await forkMergeCandidate({ data: { id: experiment.id, candidate: candidate.id } }); refreshMerge(queryClient) })

  return <div data-merge="candidates" className="grid min-h-0 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,28rem)]">
    <section aria-label="Lineage" className="min-w-0 space-y-2">
      <div className="flex items-baseline gap-2">
        <h2 className="font-serif text-ui font-semibold">Lineage</h2>
        <span className="text-small text-muted-foreground">{plural(experiment.candidates.length, 'candidate')} · {plural(inRam.size, 'candidate')} in RAM{ids.length > 1 ? ' · comparing two' : ''}</span>
        <Button size="sm" variant="outline" className="ml-auto" onClick={() => setExporting('import')}><FileInput className="size-3.5" />Import recipe…</Button>
      </div>
      {experiment.candidates.length
        ? <div className="max-h-[70vh] overflow-auto rounded-xl border border-border bg-card/30"><LineageTree candidates={experiment.candidates} residency={residency} experimentId={experiment.id} selected={ids} best={best} onSelect={select} /></div>
        : <EmptyState title="No candidates yet" action={<Button variant="outline" onClick={() => setExporting('import')}><FileInput className="size-4" />Import a recipe…</Button>}>
          Press Merge on the Build tab. Every merge, XY cell and optimizer trial lands here, in a tree by where it came from.
        </EmptyState>}
    </section>

    <div className="min-w-0 space-y-4">
      {error ? <p role="alert" className="text-small text-destructive">{error}</p> : null}
      {first
        ? <>
          <Detail view={view} candidate={first} inRam={inRam.has(first.id)} busy={busy}
            onLoad={() => void fork(first).then(() => onOpenBuild())} onFork={() => void fork(first)}
            onDrop={() => void run(async () => { await dropMergeCandidates({ data: { id: experiment.id, candidates: [first.id] } }); refreshMerge(queryClient) })}
            onSave={() => setSaving(first)} onExport={() => setExporting(first)} onRename={() => setRenaming(first)} onDelete={() => setDeleting(first)} />
          {second ? <div className={cn('space-y-2 border-t border-border pt-3')}><RecipeDiff experiment={experiment} a={first} b={second} /></div> : <p className="text-[11px] text-muted-foreground">Ctrl/⌘ or Shift click another candidate to see how the two recipes differ.</p>}
        </>
        : <EmptyState variant="inline" title="Select a candidate">Its recipe, report and actions show here.</EmptyState>}
    </div>

    <MergeSaveDialog experiment={experiment} candidate={saving} renders={view.renders} onClose={() => setSaving(null)} />
    <ExportDialog experimentId={experiment.id} open={exporting !== null} candidate={exporting && exporting !== 'import' ? exporting : null} initialTab={exporting === 'import' ? 'import' : undefined} onClose={() => setExporting(null)} />
    {renaming ? <RenameDialog candidate={renaming} onClose={() => setRenaming(null)} onSubmit={(name) => renameMergeCandidate({ data: { id: experiment.id, candidate: renaming.id, name } }).then(() => refreshMerge(queryClient))} /> : null}
    {deleting ? <ConfirmDialog open onOpenChange={(open) => { if (!open) setDeleting(null) }} title="Delete this candidate?" destructive confirmLabel="Delete"
      description={`“${deleting.name}” leaves the experiment and RAM, with its test renders.${deleting.saved ? ' The files already saved to Weightroom stay.' : ''}`}
      onConfirm={() => deleteMergeCandidate({ data: { id: experiment.id, candidate: deleting.id } }).then(() => refreshMerge(queryClient))} /> : null}
  </div>
}

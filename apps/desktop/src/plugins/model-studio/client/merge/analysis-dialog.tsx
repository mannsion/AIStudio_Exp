import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Boxes, GitCompareArrows, Layers, PieChart } from 'lucide-react'
import { type ReactNode, useMemo, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Modal } from '~/components/ui/modal'
import { Segmented } from '~/components/ui/segmented'
import { duration, errorMessage } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { MergeAnalysis, MergeAnalysisSpec, MergeComponent, MergeSource } from '~/plugins/model-studio/contracts/merge'
import { type MergeExperimentView, startMergeAnalysis } from './api'
import { SourceBadge } from './theme'

type Kind = MergeAnalysisSpec['kind']

const KINDS: { kind: Kind; title: string; icon: typeof Boxes; text: string }[] = [
  { kind: 'compare', title: 'Compare', icon: GitCompareArrows, text: 'Where do these models differ, and where will a merge of them fight? Block by block against an anchor.' },
  { kind: 'decompose', title: 'Decompose', icon: PieChart, text: 'What is this model made of? Its change from a base, explained as a mix of its parents.' },
  { kind: 'contribution', title: 'Contribution', icon: Layers, text: 'Which source did each block of a candidate end up closest to?' },
]
const SPEEDS = [
  { value: '0.1', label: 'Fast · 10%' },
  { value: '0.25', label: 'Balanced · 25%' },
  { value: '1', label: 'Exact · 100%' },
]
const COMPONENTS: { value: MergeComponent; label: string }[] = [{ value: 'model', label: 'Model' }, { value: 'text_encoder', label: 'Text encoder' }, { value: 'vae', label: 'VAE' }]
/** What the engine reads per second when it streams two or three files side by side (a plain guess, shown as "about"). */
const BYTES_PER_SECOND = 1.4e9

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return <div className="space-y-1.5">
    <div className="flex items-baseline gap-2"><span className="text-small font-medium">{label}</span>{hint ? <span className="text-[11px] text-muted-foreground">{hint}</span> : null}</div>
    {children}
  </div>
}

function SourceChip({ source, on, onClick, disabled }: { source: MergeSource; on: boolean; onClick: () => void; disabled?: boolean }) {
  return <button type="button" disabled={disabled} aria-pressed={on} onClick={onClick} title={source.name}
    className={cn('inline-flex max-w-52 items-center gap-1.5 rounded-md border px-1.5 py-1 text-small transition-colors duration-150 disabled:opacity-40',
      on ? 'border-primary bg-primary/10 text-foreground' : 'border-border text-muted-foreground hover:bg-accent hover:text-foreground')}>
    <SourceBadge id={source.id} size="xs" /><span className="truncate">{source.name}</span>
  </button>
}

/**
 * New analysis: a kind (Compare / Decompose / Contribution), the models it looks at, how much of each tensor to read, and an
 * estimate. Starting it queues the analysis on the merge engine (`startMergeAnalysis`); the Analyze tab shows its progress.
 */
export function AnalysisDialog({ open, onOpenChange, view, onStarted }: {
  open: boolean
  onOpenChange: (open: boolean) => void
  view: MergeExperimentView
  onStarted?: (analysis: MergeAnalysis) => void
}) {
  const { experiment } = view
  const client = useQueryClient()
  const [kind, setKind] = useState<Kind>('compare')
  const [component, setComponent] = useState<MergeComponent>('model')
  const [members, setMembers] = useState<string[]>([])
  const [anchor, setAnchor] = useState('')
  const [base, setBase] = useState('')
  const [target, setTarget] = useState('')
  const [parents, setParents] = useState<string[]>([])
  const [candidate, setCandidate] = useState('')
  const [sample, setSample] = useState('0.25')

  const sources = useMemo(() => experiment.sources.filter((source) => source.feeds === component), [experiment.sources, component])
  const ready = experiment.candidates.filter((item) => item.status === 'ready')
  const toggle = (list: string[], id: string) => list.includes(id) ? list.filter((item) => item !== id) : [...list, id]

  // the defaults a first open shows: every source, the first as the anchor, the last as the target of a decomposition
  const picked = members.filter((id) => sources.some((s) => s.id === id))
  const effMembers = picked.length ? picked : sources.map((s) => s.id)
  const effAnchor = effMembers.includes(anchor) ? anchor : effMembers[0] ?? ''
  const effBase = base && sources.some((s) => s.id === base) ? base : ''
  const effTarget = sources.some((s) => s.id === target) ? target : sources[sources.length - 1]?.id ?? ''
  const effDecBase = effBase && effBase !== effTarget ? effBase : sources.find((s) => s.id !== effTarget)?.id ?? ''
  const effParents = parents.filter((id) => id !== effTarget && id !== effDecBase && sources.some((s) => s.id === id))
  const parentChoices = sources.filter((s) => s.id !== effTarget && s.id !== effDecBase)
  const effCandidate = ready.some((c) => c.id === candidate) ? candidate : ready[ready.length - 1]?.id ?? ''

  const spec: MergeAnalysisSpec | null = (() => {
    const fraction = Number(sample)
    if (kind === 'compare') return effMembers.length >= 2 && effAnchor ? { kind, component, members: effMembers, anchor: effAnchor, base: effBase && effBase !== effAnchor ? effBase : null, sample: fraction } : null
    if (kind === 'decompose') {
      const chosen = effParents.length ? effParents : parentChoices.map((s) => s.id)
      return effTarget && effDecBase && chosen.length ? { kind, component, target: effTarget, parents: chosen, base: effDecBase, sample: fraction } : null
    }
    return effCandidate && sources.length >= 2 ? { kind, component, candidate: effCandidate, members: effMembers, sample: fraction } : null
  })()

  const involved = !spec ? [] : spec.kind === 'compare' ? [...spec.members, ...(spec.base ? [spec.base] : [])]
    : spec.kind === 'decompose' ? [spec.target, spec.base, ...spec.parents] : spec.members
  const bytes = [...new Set(involved)].reduce((sum, id) => sum + (sources.find((s) => s.id === id)?.size ?? 0), 0)
  const seconds = (bytes * Number(sample)) / BYTES_PER_SECOND + 4

  const start = useMutation({
    mutationFn: () => startMergeAnalysis({ data: { id: experiment.id, spec: spec! } }),
    onSuccess: async (analysis) => {
      await client.invalidateQueries({ queryKey: ['merge-experiment', experiment.id] })
      onStarted?.(analysis)
      onOpenChange(false)
    },
  })

  const usable = COMPONENTS.filter((item) => experiment.sources.some((s) => s.feeds === item.value))
  return <Modal open={open} onOpenChange={onOpenChange} title="New analysis" description="Measure how the models relate. The merge engine reads them tensor by tensor; nothing is merged." icon={GitCompareArrows} width="lg"
    footer={<>
      <span className="mr-auto self-center text-small text-muted-foreground tabular-nums">{spec ? `${(bytes / 1e9).toFixed(1)} GB read at ${Math.round(Number(sample) * 100)}% · about ${duration(seconds * 1000)}` : 'Pick what to analyze.'}</span>
      <Button variant="outline" onClick={() => onOpenChange(false)}>Cancel</Button>
      <Button disabled={!spec || start.isPending} onClick={() => start.mutate()}>{start.isPending ? 'Starting…' : 'Run analysis'}</Button>
    </>}>
    <div className="space-y-4">
      <div className="grid gap-2 sm:grid-cols-3" role="radiogroup" aria-label="Analysis kind">
        {KINDS.map((item) => <button key={item.kind} type="button" role="radio" aria-checked={kind === item.kind} onClick={() => setKind(item.kind)}
          className={cn('rounded-lg border p-3 text-left transition-colors duration-150', kind === item.kind ? 'border-primary bg-primary/5 ring-1 ring-primary/40' : 'border-border hover:bg-accent')}>
          <item.icon className={cn('mb-1.5 size-5', kind === item.kind ? 'text-primary' : 'text-muted-foreground')} />
          <div className="font-serif text-ui font-semibold">{item.title}</div>
          <p className="mt-0.5 text-[11px] leading-snug text-muted-foreground">{item.text}</p>
        </button>)}
      </div>

      {usable.length > 1 ? <Field label="Part of the model"><Segmented label="Component" value={component} options={usable} onChange={(value) => { setComponent(value); setMembers([]); setParents([]) }} /></Field> : null}

      {sources.length < 2 ? <p className="rounded-md border border-dashed border-border p-3 text-small text-muted-foreground">Add at least two models that feed this part on the Build tab, then analyze them.</p> : null}

      {kind === 'compare' && sources.length >= 2 ? <>
        <Field label="Models" hint="the ones to compare">
          <div className="flex flex-wrap gap-1.5">{sources.map((s) => <SourceChip key={s.id} source={s} on={effMembers.includes(s.id)} onClick={() => setMembers(toggle(effMembers, s.id))} />)}</div>
        </Field>
        <Field label="Anchor" hint="every other model is measured against it">
          <div className="flex flex-wrap gap-1.5">{effMembers.map((id) => <SourceChip key={id} source={sources.find((s) => s.id === id)!} on={effAnchor === id} onClick={() => setAnchor(id)} />)}</div>
        </Field>
        <Field label="Base" hint="optional: the model they were all trained from; adds task vectors and conflicts">
          <div className="flex flex-wrap gap-1.5">
            <button type="button" onClick={() => setBase('')} className={cn('rounded-md border px-2 py-1 text-small', !effBase ? 'border-primary bg-primary/10' : 'border-border text-muted-foreground hover:bg-accent')}>None</button>
            {sources.map((s) => <SourceChip key={s.id} source={s} on={effBase === s.id} onClick={() => setBase(s.id)} />)}
          </div>
        </Field>
      </> : null}

      {kind === 'decompose' && sources.length >= 3 ? <>
        <Field label="Target" hint="the model to explain"><div className="flex flex-wrap gap-1.5">{sources.map((s) => <SourceChip key={s.id} source={s} on={effTarget === s.id} onClick={() => setTarget(s.id)} />)}</div></Field>
        <Field label="Base" hint="the model the changes are measured from"><div className="flex flex-wrap gap-1.5">{sources.filter((s) => s.id !== effTarget).map((s) => <SourceChip key={s.id} source={s} on={effDecBase === s.id} onClick={() => setBase(s.id)} />)}</div></Field>
        <Field label="Parents" hint="the candidates it may be made of (none picked: all the rest)"><div className="flex flex-wrap gap-1.5">{parentChoices.map((s) => <SourceChip key={s.id} source={s} on={effParents.includes(s.id)} onClick={() => setParents(toggle(effParents, s.id))} />)}</div></Field>
      </> : null}
      {kind === 'decompose' && sources.length >= 2 && sources.length < 3 ? <p className="rounded-md border border-dashed border-border p-3 text-small text-muted-foreground">A decomposition needs a target, a base and at least one parent: three models.</p> : null}

      {kind === 'contribution' && sources.length >= 2 ? <>
        <Field label="Candidate" hint="a merged candidate in RAM or merged again from its recipe">
          {ready.length
            ? <div className="flex flex-wrap gap-1.5">{ready.map((item) => <button key={item.id} type="button" onClick={() => setCandidate(item.id)}
              className={cn('rounded-md border px-2 py-1 text-small', effCandidate === item.id ? 'border-primary bg-primary/10' : 'border-border text-muted-foreground hover:bg-accent')}>{item.name}</button>)}</div>
            : <p className="text-small text-muted-foreground">No ready candidate yet. Merge one on the Build tab first.</p>}
        </Field>
        <Field label="Compared with"><div className="flex flex-wrap gap-1.5">{sources.map((s) => <SourceChip key={s.id} source={s} on={effMembers.includes(s.id)} onClick={() => setMembers(toggle(effMembers, s.id))} />)}</div></Field>
      </> : null}

      <Field label="Speed" hint="the share of each tensor that is read; 10% is ten times faster and nearly as telling">
        <Segmented label="Speed" value={sample} options={SPEEDS} onChange={setSample} />
      </Field>
      {start.error ? <p role="alert" className="text-small text-destructive">{errorMessage(start.error)}</p> : null}
    </div>
  </Modal>
}

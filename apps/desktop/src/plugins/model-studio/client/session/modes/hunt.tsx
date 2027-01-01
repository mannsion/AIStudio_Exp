import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Play, Square } from 'lucide-react'
import { useState } from 'react'
import { Button } from '~/components/ui/button'
import { FormField } from '~/components/forms/field'
import { ErrorLine } from '~/components/ui/alert'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Progress } from '~/components/ui/progress'
import { errorMessage } from '~/lib/format'
import { Textarea } from '~/components/ui/textarea'
import { usePolicies } from '~/lib/policies/context'
import { componentKey } from '~/plugins/model-studio/domain/trace'
import { Scatter } from '../../graphs/scatter'
import { getForgeHunt, sendHuntToForge, startForgeHunt, stopForgeHunt } from '../../api'
import type { ModeProps } from '../actions'
import { loraColor } from '../colors'

/** Hunt: the trait to look for, its progress, per-component evidence, the signature it gives and its check on held-out prompts. */
export function HuntMode({ sessionId, session, actions }: ModeProps) {
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const task = session.task?.kind === 'hunt' ? session.task : session.lastTask?.kind === 'hunt' ? session.lastTask : null
  const hunt = useQuery({
    queryKey: ['forge-hunt', sessionId, task?.hunt],
    queryFn: () => getForgeHunt({ data: { sessionId, huntId: task!.hunt } }),
    enabled: Boolean(task),
    refetchInterval: (query) => query.state.data && (query.state.data.state === 'running' || query.state.data.state === 'analyzing') ? 2000 : false,
  })
  const [trait, setTrait] = useState('')
  const [rubric, setRubric] = useState('')
  const [phrase, setPhrase] = useState('')
  const [prompts, setPrompts] = useState('')
  const [budget, setBudget] = useState(String(policies.studio.hunt.rendersMin))
  const [active, setActive] = useState<string | null>(null)
  const data = hunt.data
  const live = data?.state === 'running' || data?.state === 'analyzing'
  const refresh = () => { void queryClient.invalidateQueries({ queryKey: ['forge-session', sessionId] }); void queryClient.invalidateQueries({ queryKey: ['forge-hunt', sessionId] }) }
  const ready = trait.trim() && rubric.trim() && phrase.trim()
  const bounds = policies.studio.hunt

  return <section aria-label="Hunt" data-forge="hunt" className="grid gap-4 p-3 lg:grid-cols-[18rem_minmax(0,1fr)]">
    <form className="space-y-2" onSubmit={(event) => {
      event.preventDefault()
      if (!ready || live) return
      void actions.guard(() => startForgeHunt({ data: { sessionId, trait: trait.trim(), rubric: rubric.trim(), phrase: phrase.trim(), prompts: prompts.split('\n').map((line) => line.trim()).filter(Boolean), budget: Number(budget) } })).then(refresh)
    }}>
      <h3 className="text-small font-medium">Trait</h3>
      <Input value={trait} onChange={(event) => setTrait(event.target.value)} placeholder="Name: good hands" aria-label="Trait" className="h-7" />
      <Textarea value={rubric} onChange={(event) => setRubric(event.target.value)} rows={3} placeholder="Judge rubric: what 0 and 10 look like" aria-label="Judge rubric" />
      <Input value={phrase} onChange={(event) => setPhrase(event.target.value)} placeholder="Mask phrase: hands" aria-label="Segmentation phrase" className="h-7" />
      <Textarea value={prompts} onChange={(event) => setPrompts(event.target.value)} rows={4} placeholder="Prompts, one per line (empty: the agent writes them)" aria-label="Prompts" />
      <FormField size="sm" inline label="Renders"><NumberBox ariaLabel="Render budget" min={bounds.rendersMin} max={bounds.rendersMax} integer value={Number(budget)} onCommit={(next) => setBudget(String(next))} className="h-7 w-24" /></FormField>
      <div className="flex gap-2">
        {live && task ? <Button type="button" size="sm" variant="outline" onClick={() => void actions.guard(() => stopForgeHunt({ data: { sessionId, huntId: task.hunt } })).then(refresh)}><Square className="size-3.5" />Stop</Button>
          : <Button type="submit" size="sm" disabled={!ready}><Play className="size-3.5" />Start hunt</Button>}
      </div>
      <p className="text-[10px] text-muted-foreground">The rack’s LoRAs are the pool. Each render is rated on the trait, traced, and its components correlated with the score. Starting a hunt sets it up; Bit carries it on step by step (it rates by sight), so ask Bit to continue it.</p>
    </form>
    <div className="min-w-0 space-y-3">
      {!task ? <EmptyState variant="inline" title="No hunt yet. Set up a trait, or ask Bit to hunt one." />
        : hunt.isError ? <ErrorLine variant="inline" message={errorMessage(hunt.error)} />
        : !data ? <LoadingLine what="the hunt" className="text-small" />
        : <>
          <div className="flex items-center gap-3 text-small">
            <span className="font-medium">{data.trait}</span><span className="text-muted-foreground">{data.state}{data.error ? ` · ${data.error}` : ''}</span>
            <Progress size="sm" label="Hunt progress" fraction={data.renders.length / Math.max(1, data.budget)} className="w-40" />
            <span className="text-muted-foreground tabular-nums">{data.renders.length} of {data.budget} renders</span>
          </div>
          {data.result ? <>
            <div className="grid gap-3 md:grid-cols-2">
              <Scatter xLabel="correlation ρ" yLabel="effect size" active={active} onActivate={setActive}
                points={data.result.components.map((item) => ({ key: componentKey(item.ref), x: item.rho, y: item.effect, color: loraColor(item.ref.sha256), label: `${item.ref.block === 'global' ? 'global' : `b${item.ref.block}`}.${item.ref.module}#${item.ref.k} (p ${item.p.toFixed(3)})` }))} />
              <div className="space-y-1">
                <h4 className="text-small font-medium">Signature</h4>
                <ul className="max-h-48 space-y-0.5 overflow-y-auto text-small">
                  {data.result.components.slice().sort((a, b) => Math.abs(b.rho) - Math.abs(a.rho)).slice(0, 20).map((item) => <li key={componentKey(item.ref)} className="flex items-center gap-2" onPointerEnter={() => setActive(componentKey(item.ref))}>
                    <i className="size-2 rounded-full" style={{ background: loraColor(item.ref.sha256) }} /><span className="flex-1 truncate font-mono text-[11px]">{item.ref.block === 'global' ? 'global' : `b${item.ref.block}`}.{item.ref.module}#{item.ref.k}</span>
                    <span className={item.rho >= 0 ? 'text-primary' : 'text-destructive'}>{item.rho >= 0 ? '+' : ''}{item.rho.toFixed(2)}</span></li>)}
                </ul>
              </div>
            </div>
            <div className="rounded-md border border-border bg-card p-2 text-small">
              <p className="font-medium">Causal check</p>
              {data.result.causal ? <p className="text-muted-foreground">On {data.result.causal.prompts} held-out prompts the trait moved by {data.result.causal.delta.toFixed(2)} (spread {data.result.causal.spread.toFixed(2)}) with the signature on versus off.</p>
                : <p className="text-muted-foreground">Not checked yet.</p>}
            </div>
            <Button size="sm" disabled={!data.result.signature} onClick={() => void actions.guard(() => sendHuntToForge({ data: { sessionId, huntId: data.id } })).then(() => { void actions.patch({ mode: 'forge' }); refresh() })}>Send to Forge</Button>
          </> : <EmptyState variant="inline" title={live ? 'Rendering, rating and tracing…' : 'No result yet.'} />}
        </>}
    </div>
  </section>
}

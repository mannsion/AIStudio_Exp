import { useQueryClient } from '@tanstack/react-query'
import { Gauge, LoaderCircle } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Button } from '~/components/ui/button'
import { FormField } from '~/components/forms/field'
import { ErrorLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Select } from '~/components/ui/select'
import { errorMessage } from '~/lib/format'
import { usePolicies } from '~/lib/policies/context'
import { FORGE_BLOCKS, type ComponentRef } from '~/plugins/model-studio/contracts/types'
import { attribute, type RankedComponent } from '~/plugins/model-studio/domain/attribution'
import { bucketSteps, componentKey, inside, moduleIndex, moduleKey, parseComponentKey, push } from '~/plugins/model-studio/domain/trace'
import { forgeRenderUrl } from '../../api'
import { RankedBars } from '../../graphs/bars'
import { WeightFlow, type FlowSelection } from '../../graphs/heatmap'
import { PushOverlay, SpatialMap } from '../../graphs/overlay'
import { useTrace } from '../../graphs/trace-loader'
import { createForgeSignature } from '../../api'
import type { ModeProps } from '../actions'
import { loraColor } from '../colors'

const shortModule = (module: string) => module.replace(/^attn\./, '').replace(/^img_mlp\./, 'mlp.')
const componentLabel = (ref: ComponentRef) => `${ref.block === 'global' ? 'global' : `b${ref.block}`}.${shortModule(ref.module)}#${ref.k}`

/** The push of one module across the steps, as a line. */
function Sparkline({ values, color }: { values: number[]; color: string }) {
  const max = Math.max(1e-9, ...values)
  const points = values.map((value, index) => `${(index / Math.max(1, values.length - 1)) * 160},${34 - (value / max) * 32}`).join(' ')
  return <svg viewBox="0 0 160 36" className="h-9 w-40 rounded border border-border bg-muted/40" aria-label="Push per step"><polyline points={points} fill="none" stroke={color} strokeWidth={1.5} /></svg>
}

/**
 * Trace, the centerpiece: the weight flow of each LoRA (blocks × modules by steps), the render with the picked blocks’ spatial
 * push painted over it, the ranked components behind one feature (tick them into a signature or an ablation), and the
 * inspector of one component.
 */
export function TraceMode({ sessionId, render, actions, queue }: ModeProps) {
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const trace = useTrace(sessionId, render?.id ?? null, render?.trace?.at ?? null)
  const [selection, setSelection] = useState<FlowSelection | null>(null)
  const [lora, setLora] = useState(0)
  const [range, setRange] = useState<[number, number]>([0, FORGE_BLOCKS - 1])
  const [bucket, setBucket] = useState(0)
  const [featureId, setFeatureId] = useState<string>('')
  const [checked, setChecked] = useState<ReadonlySet<string>>(new Set())
  const [active, setActive] = useState<string | null>(null)
  const [name, setName] = useState('')
  const data = trace.data
  const header = data?.header
  const working = Boolean(render && queue.running.some((item) => item.renderId === render.id))

  const features = (render?.features ?? []).filter((feature) => header?.features.includes(feature.id))
  const feature = features.find((item) => item.id === featureId) ?? features[0] ?? null
  const featureIndex = feature && header ? header.features.indexOf(feature.id) : -1
  const buckets = useMemo(() => {
    if (!header || !selection) return undefined
    const hit = header.buckets.map((_, index) => index).filter((index) => { const [from, to] = bucketSteps(header, index); return from <= selection.step1 && to - 1 >= selection.step0 })
    return hit.length ? hit : undefined
  }, [header, selection])
  const attribution = useMemo(() => data && featureIndex >= 0 ? attribute(data, featureIndex, { buckets, top: policies.studio.trace.componentsTop }) : null, [data, featureIndex, buckets, policies.studio.trace.componentsTop])

  if (!render) return <p className="p-4 text-small text-muted-foreground">Select a render in the column on the right.</p>
  if (!render.trace) return <div className="space-y-2 p-4 text-small">
    <p className="text-muted-foreground">This render has not been traced. A trace re-runs the same picture with the tracer inside the model and records which LoRA components pushed which parts, step by step.</p>
    <Button size="sm" disabled={render.status !== 'complete' || working} data-forge="trace" onClick={() => void actions.trace(render.id)}>{working ? <LoaderCircle className="size-3.5 animate-spin" /> : <Gauge className="size-3.5" />}Trace this render <kbd className="ml-1 font-sans opacity-70">T</kbd></Button>
  </div>
  if (trace.isPending) return <LoadingLine what="the trace" className="p-4 text-small" />
  if (trace.isError || !data || !header) return <ErrorLine variant="inline" className="p-4" message={trace.error ? errorMessage(trace.error) : 'The trace could not be read.'} />

  const colors = header.loras.map((item) => loraColor(item.sha256 || item.name))
  const refs = (keys: Iterable<string>) => [...keys].map(parseComponentKey)
  const ranked = attribution?.ranked ?? []
  const rankedByKey = new Map<string, RankedComponent>(ranked.map((item) => [componentKey(item.ref), item]))
  const chosen = refs(checked)
  function pick(next: FlowSelection | null) {
    setSelection(next)
    if (next && header) { setRange([next.block0, next.block1]); setBucket(Math.max(0, header.buckets.filter((start) => start <= next.step0).length - 1)) }
  }
  async function makeSignature() {
    if (!feature || !chosen.length) return
    const made = await actions.guard(() => createForgeSignature({ data: { sessionId, renderId: render!.id, feature: feature.id, name: name.trim() || feature.name, components: chosen } }))
    if (made) { setName(''); setChecked(new Set()); void queryClient.invalidateQueries({ queryKey: ['forge-session', sessionId] }) }
  }
  const inspected = active ? rankedByKey.get(active) ?? null : null
  const inspectedLora = inspected ? header.loras.findIndex((item) => item.sha256 === inspected.ref.sha256) : -1
  const inspectedModule = inspected && inspectedLora >= 0 ? moduleIndex(header, inspectedLora, moduleKey(inspected.ref.block, inspected.ref.module)) : -1

  return <section aria-label="Trace" className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,24rem),1fr))] gap-4 p-3">
    <div className="min-w-0 space-y-3">
      <h3 className="text-small font-medium">Weight flow</h3>
      <div className="grid gap-3 md:grid-cols-[repeat(auto-fit,minmax(16rem,1fr))]">
        {header.loras.map((item, l) => <div key={item.sha256 || item.name} className="space-y-1 rounded-md border border-border bg-card p-2">
          <button type="button" onClick={() => setLora(l)} aria-pressed={lora === l} className="flex w-full items-center gap-1.5 text-left text-small font-medium">
            <i className="size-2.5 rounded-full" style={{ background: colors[l] }} /><span className="truncate">{item.name}</span><span className="ml-auto text-[10px] text-muted-foreground">{item.strength}</span></button>
          <WeightFlow trace={data} lora={l} selection={selection} onSelect={pick} />
        </div>)}
      </div>
    </div>
    <div className="min-w-0 space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <h3 className="text-small font-medium">Where it pushed</h3>
        <FormField size="sm" inline label="LoRA" htmlFor="trace-lora">
          <Select id="trace-lora" value={lora} onChange={(event) => setLora(Number(event.target.value))} containerClassName="w-36" className="h-7 pl-2 text-small">{header.loras.map((item, l) => <option key={l} value={l}>{item.name}</option>)}</Select></FormField>
      </div>
      {data.spatial ? <PushOverlay src={forgeRenderUrl(sessionId, render.id, 768)} alt={render.label} trace={data} lora={lora} block0={range[0]} block1={range[1]} bucket={bucket} />
        : <p className="text-small text-muted-foreground">This trace holds no spatial map.</p>}
      <div className="grid grid-cols-[auto_1fr_auto] items-center gap-x-2 gap-y-1 text-small">
        <span>Blocks</span><div className="flex gap-2">
          <input type="range" aria-label="First block" min={0} max={FORGE_BLOCKS - 1} value={range[0]} onChange={(event) => setRange([Math.min(Number(event.target.value), range[1]), range[1]])} className="min-w-0 flex-1" />
          <input type="range" aria-label="Last block" min={0} max={FORGE_BLOCKS - 1} value={range[1]} onChange={(event) => setRange([range[0], Math.max(Number(event.target.value), range[0])])} className="min-w-0 flex-1" /></div>
        <span className="tabular-nums text-muted-foreground">{range[0]}–{range[1]}</span>
        <span>Steps</span><input type="range" aria-label="Step bucket" min={0} max={Math.max(0, header.buckets.length - 1)} value={bucket} onChange={(event) => setBucket(Number(event.target.value))} />
        <span className="tabular-nums text-muted-foreground">{bucketSteps(header, bucket).join('–')}</span>
      </div>

      <div className="flex flex-wrap items-center gap-2 border-t border-border pt-3">
        <h3 className="text-small font-medium">Feature attribution</h3>
        <Select aria-label="Feature" value={feature?.id ?? ''} onChange={(event) => setFeatureId(event.target.value)} containerClassName="w-44" className="h-7 pl-2 text-small" disabled={!features.length}>
          {features.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</Select>
        {selection ? <span className="text-[10px] text-muted-foreground">blocks {selection.block0}–{selection.block1} · steps {selection.step0}–{selection.step1}</span> : <span className="text-[10px] text-muted-foreground">all steps</span>}
      </div>
      {!features.length ? <p className="text-small text-muted-foreground">Dissect this render first: attribution needs a named feature with a mask in the trace.</p>
        : attribution ? <>
          <RankedBars items={ranked.map((item) => ({ key: componentKey(item.ref), label: componentLabel(item.ref), color: colors[header.loras.findIndex((entry) => entry.sha256 === item.ref.sha256)] ?? 'gray', value: item.score,
            detail: `in ${item.inside.toFixed(3)} · ×${item.specificity.toFixed(1)} · ${item.stepsActive} steps` }))}
            checked={checked} onCheck={(key, on) => setChecked((current) => { const next = new Set(current); if (on) next.add(key); else next.delete(key); return next })} active={active} onActivate={setActive} />
          <p className="text-[10px] text-muted-foreground">Top components carry {(100 - attribution.unexplained * 100).toFixed(0)}% of the push inside the feature.</p>
          <div className="flex flex-wrap items-center gap-2">
            <Input value={name} onChange={(event) => setName(event.target.value)} placeholder={feature ? `${feature.name} signature` : 'Signature name'} aria-label="Signature name" className="h-7 w-48" />
            <Button size="xs" disabled={!chosen.length} onClick={() => void makeSignature()}>Make signature ({chosen.length})</Button>
            <Button size="xs" variant="outline" disabled={!chosen.length || working} onClick={() => void actions.ablate(render.id, 'keep', { components: chosen })}>Only these</Button>
            <Button size="xs" variant="outline" disabled={!chosen.length || working} onClick={() => void actions.ablate(render.id, 'drop', { components: chosen })}>Without these</Button>
          </div>
        </> : null}

      {inspected ? <div className="space-y-2 rounded-md border border-border bg-card p-2 text-small" aria-label="Component inspector">
        <p className="flex items-center gap-2 font-medium"><i className="size-2.5 rounded-full" style={{ background: colors[inspectedLora] }} />{header.loras[inspectedLora]?.name} · {componentLabel(inspected.ref)}</p>
        <div className="flex flex-wrap gap-3">
          {inspectedLora >= 0 && typeof inspected.ref.block === 'number' && data.spatial ? <SpatialMap trace={data} lora={inspectedLora} block={inspected.ref.block} bucket={bucket} /> : null}
          <div className="space-y-1">
            {inspectedModule >= 0 ? <Sparkline values={Array.from({ length: header.steps }, (_, step) => push(data, inspectedLora, inspectedModule, step))} color={colors[inspectedLora]} /> : null}
            <p className="text-[10px] text-muted-foreground">inside {inspected.inside.toFixed(3)} · outside {inspected.outside.toFixed(3)} · specificity ×{inspected.specificity.toFixed(1)} · {inspected.stepsActive} steps</p>
            <p className="text-[10px] text-muted-foreground">{inspected.ablation === undefined ? 'Not ablated yet.' : `Ablation: the feature moved ${inspected.ablation.toFixed(2)}.`}</p>
          </div>
        </div>
        {inspectedModule >= 0 ? <ul className="flex flex-wrap gap-x-3 text-[10px] text-muted-foreground">
          {header.features.map((id, f) => id ? <li key={id}>{render.features.find((item) => item.id === id)?.name ?? id}: {header.buckets.reduce((sum, _, b) => sum + inside(data, inspectedLora, inspectedModule, inspected.ref.k, b, f), 0).toFixed(3)}</li> : null)}
        </ul> : null}
      </div> : null}
    </div>
  </section>
}

import { useQueryClient } from '@tanstack/react-query'
import { Hammer, Save } from 'lucide-react'
import { useState } from 'react'
import { Button } from '~/components/ui/button'
import { FormField } from '~/components/forms/field'
import { EmptyState } from '~/components/ui/empty-state'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { plural } from '~/lib/format'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import type { ForgeDraft } from '~/plugins/model-studio/contracts/types'
import { composeSpec, draftComponents, estimateRank } from '~/plugins/model-studio/domain/forge'
import { forgeRenderUrl } from '../../api'
import { forgeSignatures, updateForgeDraft } from '../../api'
import type { ModeProps } from '../actions'
import { RackChip } from '../rack-chip'

const RANKS = [4, 8, 16, 32, 64, 128]

/** Forge: the drafts — signatures and components with their scales, the rank, the previews against the baseline — and Save LoRA…. */
export function ForgeMode({ sessionId, session, renders, actions, saveDraft }: ModeProps) {
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const [picked, setPicked] = useState<string | null>(null)
  const draft: ForgeDraft | undefined = session.drafts.find((item) => item.id === picked) ?? session.drafts.at(-1)
  const sources = session.rack.map((item) => ({ name: item.name, sha256: item.sha256 }))
  const edit = async (patch: { rank?: number | null; parts?: { signature: string; scale: number }[] }) => {
    if (!draft) return
    await actions.guard(() => updateForgeDraft({ data: { sessionId, draftId: draft.id, patch } }))
    void queryClient.invalidateQueries({ queryKey: ['forge-session', sessionId] })
  }
  const [forging, setForging] = useState(false)
  const forge = async (signatures: string[]) => {
    setForging(true)
    const made = await actions.guard(() => forgeSignatures({ data: { sessionId, signatures } }))
    setForging(false)
    if (made) { setPicked(made.draft); void queryClient.invalidateQueries({ queryKey: ['forge-session', sessionId] }) }
  }
  const spec = draft ? composeSpec(draft, session.signatures, sources) : null
  const rank = spec ? estimateRank(spec) : null
  const components = draft ? draftComponents(draft, session.signatures) : []
  const score = (id: string) => renders.find((item) => item.id === id)?.concept ?? null
  const baseline = renders.filter((item) => item.concept !== null && !item.tags.includes('preview') && item.status === 'complete').sort((a, b) => b.concept! - a.concept!)[0]

  // a preview next to the render of the same seed made with the whole LoRAs, when there is one: the same picture but for the LoRAs
  const seedOf = (id: string) => renders.find((item) => item.id === id)?.label.match(/seed (\d+)/)?.[1] ?? null
  const original = (id: string) => { const seed = seedOf(id); return seed ? renders.find((item) => !item.tags.includes('preview') && item.status === 'complete' && seedOf(item.id) === seed) ?? null : null }
  const done = (id: string) => renders.find((item) => item.id === id)?.status === 'complete'

  return <section aria-label="Forge" data-forge="forge" className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,16rem),1fr))] gap-4 p-3">
    <div className="space-y-3">
      <h3 className="text-small font-medium">Signatures</h3>
      {session.signatures.length ? <ul className="space-y-1">{session.signatures.map((signature) => <li key={signature.id} data-forge={`signature:${signature.id}`} className="rounded-md border border-border bg-card p-2 text-small">
        <div className="flex items-start gap-2">
          <div className="min-w-0 flex-1">
            <p className="truncate font-medium">{signature.name}</p>
            <p className="text-[10px] text-muted-foreground">{signature.feature} · {plural(signature.components.length, 'component')}{signature.causal ? ` · causal Δ ${signature.causal.delta.toFixed(2)}` : ' · not proven'}</p>
          </div>
          <Button size="xs" variant="outline" disabled={forging} title="A new draft from this signature, with two previews" onClick={() => void forge([signature.id])}><Hammer className="size-3" />Forge</Button>
        </div>
      </li>)}</ul> : <EmptyState variant="inline" title="No signatures yet. Tick components in Trace, or run a hunt." />}
      <h3 className="pt-1 text-small font-medium">Drafts</h3>
      {session.drafts.length ? <ul className="space-y-1">{session.drafts.map((item) => <li key={item.id}>
        <button type="button" onClick={() => setPicked(item.id)} className={cn('w-full rounded-md border bg-card p-2 text-left text-small', item.id === draft?.id ? 'border-primary' : 'border-border hover:border-primary/40')}>
          <span className="block truncate font-medium">{item.form.name || 'Untitled draft'}</span>
          <span className="text-[10px] text-muted-foreground">{plural(item.parts.length, 'signature')} · {plural(item.previews.length, 'preview')}{item.saved ? ' · saved' : ''}</span>
        </button></li>)}</ul>
        : <EmptyState variant="inline" title="No draft yet. Forge a signature, or ask Bit to." />}
    </div>
    {draft && spec && rank ? <div className="min-w-0 space-y-3">
      <div className="flex items-center gap-2">
        <Hammer className="size-4 text-primary" /><h3 className="flex-1 truncate text-small font-medium">{draft.form.name || 'Untitled draft'}</h3>
        <Button size="sm" disabled={Boolean(draft.saved)} onClick={() => saveDraft(draft.id)}><Save className="size-3.5" />{draft.saved ? 'Saved' : 'Save LoRA…'}</Button>
      </div>
      <table className="w-full text-small">
        <thead><tr className="text-left text-[10px] uppercase tracking-wide text-muted-foreground"><th className="py-1 font-medium">Signature</th><th className="font-medium">Components</th><th className="w-24 font-medium">Scale</th></tr></thead>
        <tbody>
          {draft.parts.map((part, index) => {
            const signature = session.signatures.find((item) => item.id === part.signature)
            return <tr key={part.signature} className="border-t border-border">
              <td className="py-1 font-medium">{signature?.name ?? 'removed signature'}</td><td className="text-muted-foreground">{signature?.components.length ?? 0}</td>
              <td><NumberBox value={part.scale} step={0.1} min={-2} max={2} ariaLabel={`${signature?.name ?? 'Signature'} scale`} className="h-6 w-20 px-1"
                onCommit={(scale) => void edit({ parts: draft.parts.map((item, i) => i === index ? { ...item, scale } : item) })} /></td>
            </tr>
          })}
          {draft.extra.length ? <tr className="border-t border-border"><td className="py-1">Extra components</td><td className="text-muted-foreground">{draft.extra.length}</td><td /></tr> : null}
        </tbody>
      </table>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-small">
        <FormField size="sm" inline label="Rank" htmlFor="forge-rank">
          <Select id="forge-rank" aria-label="Target rank" value={draft.rank === null ? 'exact' : String(draft.rank)} onChange={(event) => void edit({ rank: event.target.value === 'exact' ? null : Number(event.target.value) })} containerClassName="w-28" className="h-7 pl-2 text-small">
            <option value="exact">Exact</option>{RANKS.filter((value) => value <= policies.studio.forge.rankMax).map((value) => <option key={value} value={value}>{value}</option>)}
          </Select></FormField>
        <span className="text-muted-foreground">{plural(components.length, 'component')} · {plural(rank.modules, 'module')} · rank {rank.rank}{rank.rank < rank.exact ? ` (exact would be ${rank.exact})` : ''}</span>
      </div>
      <div className="flex flex-wrap gap-1">{spec.sources.map((source) => <RackChip key={source.sha256} sha={source.sha256} name={source.name} />)}</div>
      <h4 className="text-small font-medium">Previews</h4>
      {draft.previews.length || baseline ? <ul className="grid grid-cols-[repeat(auto-fill,minmax(8rem,1fr))] gap-2">
        {baseline ? <li className="space-y-0.5"><button type="button" onClick={() => actions.select(baseline.id)} className="block w-full overflow-hidden rounded border border-border"><img src={forgeRenderUrl(sessionId, baseline.id, 256)} alt="Best render so far" className="aspect-square w-full object-cover" /></button>
          <p className="text-[10px] text-muted-foreground">best render · {baseline.concept!.toFixed(1)}</p></li> : null}
        {draft.previews.flatMap((id) => {
          const twin = original(id)
          return [
            ...(twin ? [<li key={`${id}:original`} className="space-y-0.5"><button type="button" onClick={() => actions.select(twin.id)} className="block w-full overflow-hidden rounded border border-border"><img src={forgeRenderUrl(sessionId, twin.id, 256)} alt="The same seed with the whole LoRAs" className="aspect-square w-full object-cover" /></button>
              <p className="text-[10px] text-muted-foreground">whole LoRAs · same seed</p></li>] : []),
            <li key={id} className="space-y-0.5"><button type="button" onClick={() => actions.select(id)} className="block w-full overflow-hidden rounded border border-primary/50">
              {done(id) ? <img src={forgeRenderUrl(sessionId, id, 256)} alt="Draft preview" className="aspect-square w-full object-cover" /> : <span className="flex aspect-square w-full items-center justify-center bg-muted text-[10px] text-muted-foreground">Rendering…</span>}</button>
              <p className="text-[10px] text-muted-foreground">draft preview{score(id) !== null ? ` · ${score(id)!.toFixed(1)}` : ''}</p></li>,
          ]
        })}
      </ul> : <EmptyState variant="inline" title="No previews yet. Bit renders the concept with only the draft’s components." />}
    </div> : <EmptyState variant="inline" title="Select or create a draft." />}
  </section>
}

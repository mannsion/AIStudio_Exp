import { Mic } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '~/components/ui/collapsible'
import { ago } from '~/lib/format'
import type { ScriptsItem } from '../../contracts/types'
import { type DerivedShot, takeChanges } from '../../domain/derive'
import { tryOr } from '../kit/guard'
import { ItemThumb } from '../kit/item-thumb'
import { useItem, useScripts } from '../state/hooks'

/** A picture of an item as it was when a take read it (its revision), in a small box that keeps the picture's shape. */
function RevThumb({ id, rev, voice }: { id: string; rev: number; voice: boolean }) {
  const item = useItem(id)
  const atRev = useMemo(() => (item ? { ...item, rev } : null), [item, rev])
  if (voice) return <div className="flex aspect-[3/4] w-full items-center justify-center rounded bg-muted/40 text-muted-foreground"><Mic className="size-4" aria-hidden /></div>
  return <ItemThumb item={atRev} thumb className="aspect-[3/4] w-full" />
}

/** How long a run took, from its timings (milliseconds by stage), or null when the recipe has none. */
function tookText(recipe: Record<string, unknown>): string | null {
  const timings = recipe.timings
  if (!timings || typeof timings !== 'object') return null
  const total = Object.values(timings).reduce<number>((sum, value) => sum + (typeof value === 'number' ? value : 0), 0)
  if (total <= 0) return null
  const seconds = Math.round(total / 1000)
  return seconds >= 60 ? `${Math.floor(seconds / 60)} min ${seconds % 60} s` : `${Math.max(1, seconds)} s`
}

function Fact({ label, children }: { label: string; children: string }) {
  return <div className="flex gap-2 text-small"><dt className="w-24 shrink-0 text-muted-foreground">{label}</dt><dd className="min-w-0 flex-1">{children}</dd></div>
}

/** What happened to one take: who asked for it, when, how long it took, what it was made from and sent, and what changed since. */
export function WhatHappened({ take, derived }: { take: ScriptsItem; derived: DerivedShot }) {
  const { session, items, view } = useScripts()
  const [promptOpen, setPromptOpen] = useState(false)
  if (!session) return null
  const recipe = (take.recipe ?? {}) as Record<string, unknown>
  const by = recipe.by === 'agent' ? 'Bit' : recipe.by === 'user' ? 'You' : null
  const took = tookText(recipe)
  const presetId = typeof recipe.preset === 'string' ? recipe.preset : take.basis?.preset ?? null
  const preset = presetId ? view?.presets?.find((one) => one.id === presetId)?.label ?? presetId : null
  const seed = typeof recipe.seed === 'number' || typeof recipe.seed === 'string' ? String(recipe.seed) : null
  const basis = take.basis ?? null
  const prompt = typeof recipe.prompt === 'string' ? recipe.prompt : basis?.prompt ?? null
  const changes = tryOr('could not tell what changed since the take', () => takeChanges(session, items, take, derived), null)

  return <section aria-label="What happened" className="space-y-2">
    <h3 className="text-ui font-medium">What happened</h3>
    <dl className="space-y-0.5">
      {by ? <Fact label="Asked for by">{by}</Fact> : null}
      <Fact label="Made">{ago(take.createdAt)}</Fact>
      {took ? <Fact label="Took">{took}</Fact> : null}
      {preset ? <Fact label="Preset">{preset}</Fact> : null}
      {seed ? <Fact label="Seed">{seed}</Fact> : null}
      {basis ? <Fact label="Started from">{basis.model === 'frames' ? 'A first frame' : 'References'}</Fact> : null}
    </dl>
    {take.state === 'failed' ? <p role="alert" className="rounded-md border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-small text-destructive">{take.error ?? 'This take failed.'}</p> : null}
    {basis?.inputs?.length
      ? <div className="space-y-1">
        <h4 className="text-small font-medium text-muted-foreground">Made from</h4>
        <div className="grid grid-cols-[repeat(auto-fill,minmax(5rem,1fr))] gap-2">
          {basis.inputs.map((input, index) => <div key={`${input.role}-${input.item}-${index}`} className="min-w-0 space-y-0.5">
            <RevThumb id={input.item} rev={input.rev} voice={input.role === 'voice'} />
            <p className="truncate text-[11px] text-muted-foreground" title={input.label}>{input.label}</p>
          </div>)}
        </div>
      </div>
      : null}
    {prompt
      ? <Collapsible open={promptOpen} onOpenChange={setPromptOpen} className="space-y-1">
        <CollapsibleTrigger className="text-small font-medium text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">
          Sent to H3 {promptOpen ? '(hide)' : '(show)'}
        </CollapsibleTrigger>
        <CollapsibleContent>
          <pre className="max-h-64 overflow-auto rounded-md border border-border/60 bg-muted/40 p-2 font-mono text-small whitespace-pre-wrap text-muted-foreground">{prompt}</pre>
        </CollapsibleContent>
      </Collapsible>
      : null}
    <div className="space-y-1">
      <h4 className="text-small font-medium text-muted-foreground">Changed since</h4>
      {changes === null
        ? <p className="text-small text-muted-foreground">Made before changes were tracked.</p>
        : changes.length
          ? <ul className="space-y-0.5 rounded-md border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-small text-amber-700 dark:text-amber-400">
            {changes.map((sentence) => <li key={sentence}>{sentence}</li>)}
          </ul>
          : <p className="text-small text-muted-foreground">Nothing changed since this take.</p>}
    </div>
  </section>
}

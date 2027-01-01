import { TriangleAlert } from 'lucide-react'
import { memo, useMemo } from 'react'
import type { Entity, ScriptsItem } from '../../contracts/types'
import { dressedOf } from '../../domain/derive'
import { ItemThumb } from '../kit/item-thumb'
import { useOpenItem } from '../kit/item-viewer'
import { lookLabel } from '../kit/looks'
import { useScripts } from '../state/hooks'

const VIEW_WORDS: Record<string, string> = { front: 'front', 'three-quarter': 'three-quarter', side: 'side', back: 'back', face: 'face' }

/** One dressed look: the picture, who wears what, the view, the picture it was edited from, and whether the shots still use it. */
const LookRow = memo(function LookRow({ item, label, source, sourceLabel, state, among }: {
  item: ScriptsItem
  label: string
  source: ScriptsItem | null
  sourceLabel: string | null
  /** out of date: the shots want this look made from newer pictures or words; unused: no shot shows it now */
  state: 'used' | 'stale' | 'unused'
  among: readonly string[]
}) {
  const openItem = useOpenItem()
  const dressed = dressedOf(item)
  const ready = item.state === 'ready'
  return <li className="flex min-w-0 gap-2 rounded-md border border-border/60 bg-card p-1.5">
    <ItemThumb item={item} thumb className="aspect-[3/4] w-16 shrink-0" onOpen={ready ? () => openItem(item.id, among) : undefined} />
    <div className="min-w-0 flex-1 space-y-0.5 text-small">
      <p className="truncate font-medium" title={label}>{label}</p>
      <p className="text-[11px] text-muted-foreground">{dressed ? `${VIEW_WORDS[dressed.view] ?? dressed.view} view` : 'look'}</p>
      {source
        ? <p className="flex min-w-0 items-center gap-1 text-[11px] text-muted-foreground">
          <span className="shrink-0">Edited from</span>
          <button type="button" onClick={() => openItem(source.id, [source.id])} className="min-w-0 truncate underline underline-offset-2 hover:text-foreground" title={sourceLabel ?? source.label}>
            {sourceLabel ?? source.label}
          </button>
        </p>
        : item.inputs?.[0]?.item ? <p className="text-[11px] text-muted-foreground">Edited from a picture that is gone</p> : null}
      {item.state === 'queued' ? <p className="text-[11px] text-muted-foreground">Waiting to be made</p> : null}
      {item.state === 'running' ? <p className="text-[11px] text-muted-foreground">Being made</p> : null}
      {item.state === 'failed' ? <p role="alert" className="text-[11px] break-words text-destructive">{item.error || 'It failed.'}</p> : null}
      {item.state === 'cancelled' ? <p className="text-[11px] text-muted-foreground">Stopped</p> : null}
      {ready && state === 'stale'
        ? <p className="flex items-start gap-1 text-[11px] text-amber-700 dark:text-amber-400"><TriangleAlert className="mt-px size-3 shrink-0" aria-hidden />Out of date: the front, the clothes or the look it was dressed from changed since</p>
        : null}
      {ready && state === 'unused' ? <p className="text-[11px] text-muted-foreground">No shot shows this look now</p> : null}
    </div>
  </li>
})

/**
 * A character's dressed looks: every picture of it wearing a set of things (`recipe.dressed`), newest first. One is out of date when
 * the shots want the same person, view and clothes made from newer pictures or words (its key is no longer any shot's), unused when
 * no shot shows that set now.
 */
export function LooksPanel({ entity }: { entity: Entity }) {
  const { session, items, index, derived } = useScripts()
  const looks = useMemo(() => items.filter((item) => item.kind === 'drawing' && dressedOf(item)?.entity === entity.id).sort((a, b) => b.createdAt - a.createdAt), [items, entity.id])
  const wanted = useMemo(() => {
    const keys = new Set<string>()
    const sets = new Set<string>()
    for (const shot of derived.values()) for (const look of shot.looks ?? []) if (look.entity === entity.id) { keys.add(look.key); sets.add(look.set) }
    return { keys, sets }
  }, [derived, entity.id])
  if (!session) return null
  const among = looks.filter((item) => item.state === 'ready').map((item) => item.id)
  return <section aria-label={`Looks of ${entity.name}`} className="space-y-2">
    <h3 className="text-ui font-medium">Looks</h3>
    {looks.length
      ? <ul className="grid gap-2 @xl:grid-cols-2">
        {looks.map((item) => {
          const dressed = dressedOf(item)!
          const sourceId = item.inputs?.[0]?.item ?? null
          const source = sourceId ? index.byId.get(sourceId) ?? null : null
          const state = wanted.keys.has(dressed.key) ? 'used' : wanted.sets.has(dressed.set) ? 'stale' : 'unused'
          return <LookRow key={item.id} item={item} label={lookLabel(session, item) ?? item.label} source={source}
            sourceLabel={source ? lookLabel(session, source) : null} state={state} among={among} />
        })}
      </ul>
      : <p className="text-small text-muted-foreground">No looks yet. A look is made when a shot shows {entity.name} wearing something: one picture of {entity.name} dressed, edited from the front.</p>}
  </section>
}

import { useQuery } from '@tanstack/react-query'
import { ChevronsLeft, ChevronsRight, Plus, Search } from 'lucide-react'
import { useMemo, useState } from 'react'
import { startAgentAttachmentDrag } from '~/components/agent-chat/drag-payload'
import { ErrorLine } from '~/components/ui/alert'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { Input } from '~/components/ui/input'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import { useRemembered } from '~/store/app-store'
import type { RackLora } from '~/plugins/model-studio/contracts/types'
import { loraColor, loraKey } from './colors'
import { forgeShelfQuery, type ShelfLora } from './shelf-api'

type Source = 'installed' | 'forged' | 'scout'
const SOURCES: { id: Source; label: string }[] = [{ id: 'installed', label: 'Installed' }, { id: 'forged', label: 'Forged' }, { id: 'scout', label: 'Scout' }]

/** One LoRA as a card: a color tile (its color on the rack), name, triggers and tags; drag it to the rack or into the composer. */
function ShelfCard({ lora, onRack, onAdd }: { lora: ShelfLora; onRack: boolean; onAdd: (lora: ShelfLora) => void }) {
  const key = loraKey(lora)
  return <li data-forge={`shelf:${key}`} draggable
    onDragStart={(event) => startAgentAttachmentDrag(event, [{ kind: 'forge-lora', lora: lora.lora, sha256: lora.sha256, name: lora.name, label: lora.name }])}
    className={cn('group relative flex cursor-grab items-start gap-2 rounded-md border bg-card p-2 [content-visibility:auto] [contain-intrinsic-size:auto 3.5rem]', onRack ? 'border-primary/60' : 'border-border hover:border-primary/40')}>
    <span aria-hidden className="mt-0.5 grid size-8 shrink-0 place-items-center rounded font-sans text-ui font-semibold text-white" style={{ background: loraColor(key) }}>{lora.name.slice(0, 1).toUpperCase()}</span>
    <div className="min-w-0 flex-1">
      <p className="truncate text-small font-medium" title={lora.name}>{lora.name}</p>
      <p className="truncate text-[10px] text-muted-foreground" title={lora.triggers.join(', ')}>{lora.triggers.length ? lora.triggers.join(', ') : 'no trigger words'}</p>
      {lora.forged ? <span className="mt-0.5 inline-block rounded bg-primary/10 px-1 text-[10px] text-primary">forged here</span> : null}
    </div>
    <Tip label={onRack ? 'Already on the rack' : 'Add to the rack'}>
      <button type="button" aria-label={`Add ${lora.name} to the rack`} disabled={onRack} onClick={() => onAdd(lora)}
        className="grid size-6 shrink-0 place-items-center rounded text-muted-foreground opacity-0 transition-opacity hover:bg-accent hover:text-foreground focus-visible:opacity-100 group-hover:opacity-100 disabled:opacity-30"><Plus className="size-3.5" /></button>
    </Tip>
  </li>
}

/** The shelf rail: the installed Qwen-Image LoRAs (and the ones forged here), searchable, collapsible. */
export function Shelf({ rack, onAdd }: { rack: readonly RackLora[]; onAdd: (lora: ShelfLora) => void }) {
  const shelf = useQuery(forgeShelfQuery)
  const [collapsed, setCollapsed] = useRemembered('studio.shelf.collapsed')
  const [query, setQuery] = useRemembered('studio.shelf.query')
  const [source, setSource] = useState<Source>('installed')
  const [peek, setPeek] = useState(false)
  const onRack = useMemo(() => new Set(rack.map(loraKey)), [rack])
  const shown = useMemo(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean)
    return (shelf.data ?? []).filter((item) => (source === 'forged' ? item.forged : true)
      && words.every((word) => `${item.name} ${item.triggers.join(' ')} ${item.tags.join(' ')}`.toLowerCase().includes(word)))
  }, [shelf.data, query, source])

  const rail = (narrow: boolean) => <aside aria-label="Shelf" data-forge={narrow ? undefined : 'shelf'}
    className={cn('w-9 shrink-0 flex-col items-center border-r border-border bg-card py-2', narrow ? 'hidden @max-3xl/forge:flex' : 'flex')}>
    <Tip label="Open the shelf" side="right">
      <button type="button" aria-label="Open the shelf" onClick={() => { if (narrow) setPeek(true); else setCollapsed('') }} className="grid size-7 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-foreground"><ChevronsRight className="size-4" /></button></Tip>
    <span className="mt-3 text-[10px] text-muted-foreground [writing-mode:vertical-rl]">Shelf · {shelf.data?.length ?? 0}</span>
  </aside>
  if (collapsed === '1') return rail(false)
  // in a narrow session view (the row is the `forge` container) the shelf folds to its rail by itself and opens over the view
  return <>{rail(true)}<aside aria-label="Shelf" data-forge="shelf" className={cn('flex w-60 shrink-0 flex-col border-r border-border bg-card @max-5xl/forge:w-48',
    peek ? '@max-3xl/forge:absolute @max-3xl/forge:inset-y-0 @max-3xl/forge:left-0 @max-3xl/forge:z-30 @max-3xl/forge:w-60 @max-3xl/forge:shadow-xl' : '@max-3xl/forge:hidden')}>
    <div className="flex h-9 shrink-0 items-center gap-1 border-b border-border px-2">
      <span className="flex-1 text-small font-medium">Shelf</span>
      <Tip label="Collapse the shelf"><button type="button" aria-label="Collapse the shelf" onClick={() => { if (peek) setPeek(false); else setCollapsed('1') }} className="grid size-6 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-foreground"><ChevronsLeft className="size-4" /></button></Tip>
    </div>
    <div className="shrink-0 space-y-2 border-b border-border p-2">
      <div className="relative">
        <Search className="pointer-events-none absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-muted-foreground" />
        <Input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search LoRAs" aria-label="Search LoRAs" className="h-7 pl-7" />
      </div>
      <div role="group" aria-label="Shelf source" className="flex h-6 overflow-hidden rounded-md border border-border [&>*+*]:border-l [&>*+*]:border-border">
        {SOURCES.map((item) => <button key={item.id} type="button" aria-pressed={source === item.id} onClick={() => setSource(item.id)}
          className={cn('flex-1 text-[11px] text-muted-foreground hover:bg-accent hover:text-foreground', source === item.id && 'bg-accent text-foreground')}>{item.label}</button>)}
      </div>
    </div>
    <div className="min-h-0 flex-1 overflow-y-auto p-2">
      {source === 'scout'
        ? <p className="p-2 text-small text-muted-foreground">Ask Bit to scout Civitai for LoRAs; what it finds and downloads shows up under Installed.</p>
        : shelf.isPending ? <LoadingLine what="the library" className="p-2 text-small" />
        : shelf.isError ? <ErrorLine variant="inline" message={errorMessage(shelf.error)} className="p-2" />
        : shown.length ? <ul className="space-y-1.5">{shown.map((item) => <ShelfCard key={item.lora} lora={item} onRack={onRack.has(loraKey(item))} onAdd={onAdd} />)}</ul>
        : <EmptyState variant="inline" title={source === 'forged' ? 'Nothing forged here yet.' : 'No Qwen-Image LoRA matches.'} />}
    </div>
  </aside></>
}

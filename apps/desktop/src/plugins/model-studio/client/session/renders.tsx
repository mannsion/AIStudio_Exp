import { CircleAlert, Gauge, LoaderCircle, Scissors, Star, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useRef } from 'react'
import { startPictureDrag } from '~/components/pictures/drag'
import { TileTitle } from '~/components/gallery/tile-title'
import { EmptyState } from '~/components/ui/empty-state'
import { Tip } from '~/components/ui/tooltip'
import { usePluginHost } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import type { ForgeRenderSummary } from '~/plugins/model-studio/contracts/types'
import type { ForgeQueueState } from '~/plugins/model-studio/server/context'
import { forgeRenderUrl } from '../api'
import { loraColor } from './colors'
import { openRenderViewer, renderDraggedPicture } from './render-picture'

const TAG_LABEL: Record<string, string> = { ablation: 'ablation', preview: 'forge preview', hunt: 'hunt', explore: 'explore' }

/** One render: picture (or its state), rack chips, concept score and badges. A click selects it for Dissect and Trace. */
function RenderCard({ sessionId, render, running, best, selected, onSelect, onOpen, onDelete }: {
  sessionId: string; render: ForgeRenderSummary; running: boolean; best: boolean; selected: boolean; onSelect: (id: string) => void; onOpen: (render: ForgeRenderSummary) => void; onDelete: (id: string) => void
}) {
  const ratio = render.image ? render.image.width / render.image.height : 1
  const done = render.status === 'complete'
  return <li data-forge={`render:${render.id}`} draggable={done}
    onDragStart={(event) => startPictureDrag(event, [renderDraggedPicture(sessionId, render)])}
    onDoubleClick={() => { if (done) onOpen(render) }}
    className={cn('group relative overflow-hidden rounded-md border bg-card [content-visibility:auto] [contain-intrinsic-size:auto 15rem]', selected ? 'border-primary ring-1 ring-primary/50' : 'border-border hover:border-primary/40')}>
    <button type="button" onClick={() => onSelect(render.id)} aria-pressed={selected} aria-label={`Select ${render.label}`} className="block w-full text-left outline-none focus-visible:ring-2 focus-visible:ring-ring/40">
      <div className="relative w-full bg-muted" style={{ aspectRatio: String(ratio) }}>
        {done ? <img src={forgeRenderUrl(sessionId, render.id, 512)} alt={render.label} loading="lazy" className="size-full object-cover" />
          : <div className="flex size-full items-center justify-center text-small text-muted-foreground">
              {render.status === 'failed' || render.status === 'cancelled' ? <span className="flex max-w-full flex-col items-center gap-1 px-3 text-center">
                  <span className="flex items-center gap-1 text-destructive"><CircleAlert className="size-4" />{render.status === 'failed' ? 'Failed' : 'Stopped'}</span>
                  {render.error ? <span className="line-clamp-4 text-[11px] leading-snug text-muted-foreground" title={render.error}>{render.error}</span> : null}
                </span>
                : <span className="flex items-center gap-1.5"><LoaderCircle className={cn('size-4', running && 'animate-spin')} />{running ? 'Rendering…' : 'Queued'}</span>}
            </div>}
        {best ? <span className="absolute top-1 right-1 flex items-center gap-0.5 rounded bg-black/60 px-1.5 py-0.5 text-[10px] font-medium text-white group-hover:opacity-0"><Star className="size-3 fill-amber-400 text-amber-400" />Best</span> : null}
        {render.concept !== null ? <span className="absolute top-1 left-1 rounded bg-black/60 px-1.5 py-0.5 text-[10px] font-medium text-white tabular-nums" title="Concept score">{render.concept.toFixed(1)}</span> : null}
        <span className="absolute right-1 bottom-1 flex gap-1">
          {render.traced ? <span title="Traced" className="grid size-5 place-items-center rounded bg-black/60 text-white"><Gauge className="size-3" /></span> : null}
          {render.features ? <span title={`${render.features} features`} className="flex h-5 items-center gap-0.5 rounded bg-black/60 px-1 text-[10px] text-white"><Scissors className="size-3" />{render.features}</span> : null}
        </span>
      </div>
      <div className="space-y-1 p-1.5">
        <TileTitle text={render.label} className="text-small" />
        <div className="flex flex-wrap gap-1">
          {render.loras.length ? render.loras.map((lora, index) => <span key={index} className="flex items-center gap-1 rounded border border-border px-1 text-[10px]" title={`${lora.name} at ${lora.strength}`}>
            <i className="size-1.5 rounded-full" style={{ background: loraColor(lora.name) }} />{lora.name.slice(0, 14)} {lora.strength}</span>)
            : <span className="text-[10px] text-muted-foreground">base model</span>}
          {render.tags.filter((tag) => TAG_LABEL[tag]).map((tag) => <span key={tag} className="rounded bg-primary/10 px-1 text-[10px] text-primary">{TAG_LABEL[tag]}</span>)}
        </div>
      </div>
    </button>
    <Tip label="Delete this render"><button type="button" aria-label={`Delete ${render.label}`} onClick={() => onDelete(render.id)}
      className="absolute top-1 right-1 grid size-6 place-items-center rounded bg-black/60 text-white opacity-0 transition-opacity hover:bg-destructive focus-visible:opacity-100 group-hover:opacity-100"><Trash2 className="size-3.5" /></button></Tip>
  </li>
}

/** The renders column: oldest at the top, newest at the bottom, following the newest while the view is at the bottom. */
export function Renders({ sessionId, renders, bestId, queue, selected, onSelect, onDelete }: {
  sessionId: string; renders: readonly ForgeRenderSummary[]; /** the explore task's best, as the view shows it */ bestId: string | null; queue: ForgeQueueState; selected: string | null; onSelect: (id: string) => void; onDelete: (id: string) => void
}) {
  const host = usePluginHost()
  const policies = usePolicies()
  const open = useCallback((render: ForgeRenderSummary) => { openRenderViewer(host, policies, sessionId, render) }, [host, policies, sessionId])
  const box = useRef<HTMLDivElement>(null)
  const stick = useRef(true)
  const running = new Set(queue.running.map((item) => item.renderId))
  useEffect(() => { if (stick.current) box.current?.scrollTo({ top: box.current.scrollHeight }) }, [renders.length, renders.at(-1)?.status])
  return <aside aria-label="Renders" data-forge="stream" className="flex w-60 shrink-0 flex-col border-l border-border bg-card @max-5xl/forge:w-48 @max-3xl/forge:w-40">
    <div className="flex h-9 shrink-0 items-center gap-2 border-b border-border px-3">
      <span className="flex-1 text-small font-medium">Renders</span>
      <span className="text-[10px] text-muted-foreground">{renders.length}{queue.queued ? ` · ${queue.queued} queued` : ''}{queue.failed ? ` · ${queue.failed} failed` : ''}</span>
    </div>
    <div ref={box} onScroll={(event) => { const el = event.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80 }} className="min-h-0 flex-1 overflow-y-auto p-2">
      {renders.length ? <ul className="space-y-2">{renders.map((render) => <RenderCard key={render.id} sessionId={sessionId} render={render} running={running.has(render.id)} best={render.id === bestId} selected={render.id === selected}
        onSelect={onSelect} onOpen={open} onDelete={onDelete} />)}</ul>
        : <EmptyState variant="inline" title="No renders yet. Press Run to render the concept with the rack, or ask Bit." />}
    </div>
  </aside>
}

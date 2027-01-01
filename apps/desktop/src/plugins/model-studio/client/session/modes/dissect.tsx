import { Scissors } from 'lucide-react'
import { type CSSProperties, useCallback, useMemo, useState } from 'react'
import { PictureViewer } from '~/components/pictures/viewer'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { VisionPanel } from '~/components/vision'
import { reanalyzePicture } from '~/lib/pictures/api'
import { cn } from '~/lib/utils'
import { forgeMaskUrl, forgeRenderUrl } from '../../api'
import type { ModeProps } from '../actions'
import { RackChip } from '../rack-chip'
import { useRenderPicture } from '../render-picture'

const FEATURE_COLORS = ['#ef4444', '#3b82f6', '#22c55e', '#eab308', '#a855f7', '#06b6d4', '#f97316', '#ec4899']

/**
 * Dissect: the selected render large in the shared picture viewer (zoom, metadata, vision layers, the drag grip), with each
 * named feature’s mask in its `overlay` slot (drawn on the picture, following zoom and pan), and the feature scores. What
 * vision found comes from the render's picture metadata.
 */
export function DissectMode({ sessionId, render, actions, queue }: ModeProps) {
  const [shown, setShown] = useState<Record<string, boolean>>({})
  const [wanted, setWanted] = useState('')
  const picture = useRenderPicture(sessionId, render)
  const { guard } = actions
  const { ref } = picture
  const reread = useCallback(() => { void guard(() => reanalyzePicture({ data: ref })) }, [guard, ref])
  const features = render?.features
  const renderId = render?.id
  const visible = (id: string) => shown[id] ?? true
  // the masks, drawn over the picture's own box (the viewer follows zoom and pan)
  const overlay = useMemo(() => renderId && features ? <>{features.map((feature, index) => feature.mask && (shown[feature.id] ?? true)
    ? <div key={feature.id} aria-hidden className="absolute inset-0 opacity-55"
        style={{ background: FEATURE_COLORS[index % FEATURE_COLORS.length], maskImage: `url(${forgeMaskUrl(sessionId, renderId, feature.mask)})`, maskMode: 'luminance', maskSize: '100% 100%', WebkitMaskImage: `url(${forgeMaskUrl(sessionId, renderId, feature.mask)})`, WebkitMaskSize: '100% 100%' } as CSSProperties} />
    : null)}</> : null, [features, renderId, sessionId, shown])
  if (!render) return <p className="p-4 text-small text-muted-foreground">Select a render in the column on the right.</p>
  const list = render.features
  const working = queue.running.some((item) => item.renderId === render.id)
  return <section aria-label="Dissect" className="grid h-full min-h-0 gap-3 p-3 lg:grid-cols-[minmax(0,1fr)_18rem]">
    <div className="min-h-0 overflow-hidden rounded border border-border">
      <PictureViewer src={forgeRenderUrl(sessionId, render.id)} metadata={picture.metadata ?? null} title={render.label} drag={picture.drag} overlay={overlay} />
    </div>
    <div className="min-h-0 space-y-2 overflow-y-auto">
      {render.status === 'complete' ? <section aria-label="Vision" className="space-y-1 rounded-md border border-border bg-card p-2">
        <div className="flex items-center gap-2">
          <span className="flex-1 text-small font-medium">In the picture</span>
        </div>
        <VisionPanel record={picture.metadata?.vision} onReread={reread} />
      </section> : null}
      <div className="flex items-center gap-2">
        <span className="flex-1 text-small font-medium">Features</span>
        {list.length ? <Button size="xs" variant="outline" disabled={render.status !== 'complete' || working} onClick={() => void actions.dissect(render.id)}><Scissors className="size-3" />Dissect again</Button> : null}
      </div>
      <form className="flex gap-1.5" onSubmit={(event) => {
        event.preventDefault()
        const names = [...new Set(wanted.split(',').map((name) => name.trim()).filter(Boolean))]
        if (!names.length) return
        void actions.dissect(render.id, names).then(() => setWanted(''))
      }}>
        <Input value={wanted} onChange={(event) => setWanted(event.target.value)} placeholder="hair, coat, freckles" aria-label="Features to find, separated by commas" className="h-7 min-w-0 flex-1 text-small" />
        <Button type="submit" size="xs" disabled={render.status !== 'complete' || working || !wanted.trim()}><Scissors className="size-3" />Find</Button>
      </form>
      {render.scores.concept !== null ? <p className="text-small text-muted-foreground">Concept score <span className="font-medium text-foreground tabular-nums">{render.scores.concept.toFixed(1)}</span></p> : null}
      {render.verdict ? <p className="rounded border border-border bg-muted/40 p-2 text-small">{render.verdict}</p> : null}
      {list.length ? <ul className="space-y-1">
        {list.map((feature, index) => {
          const score = render.scores.features[feature.id] ?? feature.score
          return <li key={feature.id} data-forge={`feature:${feature.id}`} className="rounded-md border border-border bg-card p-2 text-small">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={visible(feature.id)} disabled={!feature.mask} onChange={(event) => setShown({ ...shown, [feature.id]: event.target.checked })} className="size-3.5" />
              <i className="size-2.5 rounded-sm" style={{ background: FEATURE_COLORS[index % FEATURE_COLORS.length] }} />
              <span className="min-w-0 flex-1 truncate font-medium">{feature.name}</span>
              <span className={cn('tabular-nums', score === null ? 'text-muted-foreground' : '')}>{score === null ? '–' : score.toFixed(1)}</span>
            </label>
            <p className="mt-0.5 truncate text-[10px] text-muted-foreground" title={feature.phrase}>“{feature.phrase}”{feature.mask ? '' : ' · whole image'}</p>
            {feature.note ? <p className="mt-0.5 text-[10px] text-muted-foreground">{feature.note}</p> : null}
          </li>
        })}
      </ul> : <EmptyState variant="inline" title={working ? 'Working on it…' : 'No features yet. Name what is in the picture (hands, eyes, rim light…) and SAM 3 outlines each one, or ask Bit.'} />}
      {render.recipe.rack.some((lora) => !lora.muted) ? <div className="flex flex-wrap gap-1 pt-1">{render.recipe.rack.filter((lora) => !lora.muted).map((lora) => <RackChip key={lora.sha256 || lora.lora} sha={lora.sha256 || lora.lora} name={lora.name} strength={lora.strength} />)}</div> : null}
    </div>
  </section>
}

import { useQuery } from '@tanstack/react-query'
import { X } from 'lucide-react'
import { useMemo } from 'react'
import { useImageCatalog } from '~/components/image-inference/pieces'
import { Button } from '~/components/ui/button'
import { Combobox, type ComboboxOption } from '~/components/ui/combobox'
import type { LoraChoice } from '../../contracts/types'
import { editEngineOf } from '../../domain/defaults'
import { getScriptsVideoOptions } from '../api'
import { useDerived, useScripts } from '../state/hooks'

type Known = { title: string; detail?: string; triggers: string[]; adult: boolean }

/**
 * The installed LoRAs a script can choose, as pickers: `picture` the edit engine's (scene drawings and turned views are edits), `video`
 * MiniMax H3's. Each knows its title, trigger words and whether the library marks it adult (the workspace's NSFW setting decides
 * whether adult ones are listed at all).
 */
export function useLoraPickers(editEngine: string) {
  const pictures = useImageCatalog(editEngine)
  const videos = useQuery({ queryKey: ['video-scripts-video-options'], queryFn: () => getScriptsVideoOptions(), staleTime: 60_000 }).data
  const picture = useMemo(() => {
    const known = new Map<string, Known>()
    const options: ComboboxOption[] = []
    for (const lora of pictures.data?.loras ?? []) {
      known.set(lora.name, { title: lora.title || lora.name, triggers: lora.triggerWords, adult: lora.nsfw })
      options.push({ value: lora.name, label: lora.title || lora.name, detail: [lora.familyLabel, lora.nsfw ? 'adult' : ''].filter(Boolean).join(' · '), group: undefined })
    }
    return { known, options }
  }, [pictures.data])
  const video = useMemo(() => {
    const known = new Map<string, Known>()
    const options: ComboboxOption[] = []
    for (const lora of videos?.loras ?? []) {
      const words: unknown[] = Array.isArray(lora.trigger) ? lora.trigger : [lora.trigger ?? '']
      known.set(lora.name, { title: lora.title || lora.name, triggers: words.flatMap((word) => String(word).split(',')).map((word) => word.trim()).filter(Boolean), adult: lora.nsfw === true })
      options.push({ value: lora.name, label: lora.title || lora.name, ...lora.nsfw ? { detail: 'adult' } : {} })
    }
    return { known, options }
  }, [videos])
  return { picture, video }
}

/** One list of LoRAs: rows with a strength each and remove, and a searchable picker to add one. Every change applies at once. */
export function LoraList({ label, value, known, options, readOnly, onChange }: {
  label: string
  value: LoraChoice[]
  known: Map<string, Known>
  options: ComboboxOption[]
  readOnly: boolean
  onChange: (next: LoraChoice[]) => void
}) {
  const put = (name: string, patch: Partial<LoraChoice>) => onChange(value.map((one) => one.name === name ? { ...one, ...patch } : one))
  const add = (name: string) => {
    if (!name || value.some((one) => one.name === name)) return
    const found = known.get(name)
    const triggers = found?.triggers ?? []
    onChange([...value, { name, strength: 0.9, ...triggers.length ? { triggers } : {}, ...found?.adult ? { adult: true } : {} }])
  }
  const free = options.filter((option) => !value.some((one) => one.name === option.value))
  return <div className="space-y-1.5">
    <p className="text-[11px] font-medium tracking-wider text-muted-foreground uppercase">{label}</p>
    {value.length === 0 ? <p className="text-small text-muted-foreground">None.</p> : null}
    {value.map((lora) => {
      const title = known.get(lora.name)?.title || lora.name
      return <div key={lora.name} className="rounded-md border border-border bg-card px-2.5 py-1.5">
        <div className="flex items-center gap-2">
          <span className="min-w-0 flex-1 truncate text-ui" title={lora.name}>{title}{lora.adult ? <span className="ml-1.5 rounded bg-muted px-1 text-[10px] text-muted-foreground">adult</span> : null}</span>
          <input type="range" aria-label={`Strength of ${title}`} min={0} max={1.5} step={0.05} value={lora.strength} disabled={readOnly}
            onChange={(event) => put(lora.name, { strength: Number(event.target.value) })} className="w-24 shrink-0 accent-primary" />
          <input type="number" aria-label={`Strength of ${title}, as a number`} min={0} max={1.5} step={0.05} value={lora.strength} disabled={readOnly}
            onChange={(event) => { const next = Number(event.target.value); if (Number.isFinite(next)) put(lora.name, { strength: Math.min(1.5, Math.max(0, next)) }) }}
            className="h-7 w-16 shrink-0 rounded-md border border-border bg-background px-1.5 text-small tabular-nums" />
          {/* taking a LoRA off is always allowed, even where none may be added */}
          <Button variant="ghost" size="icon-sm" aria-label={`Remove ${title}`} onClick={() => onChange(value.filter((one) => one.name !== lora.name))}><X className="size-3.5" /></Button>
        </div>
        {lora.triggers?.length ? <p className="mt-0.5 truncate text-small text-muted-foreground" title={lora.triggers.join(', ')}>{lora.triggers.join(', ')}</p> : null}
      </div>
    })}
    {readOnly ? null : <Combobox value="" options={free} onChange={add} aria-label={`Add a LoRA to ${label.toLowerCase()}`} placeholder="Add a LoRA"
      searchPlaceholder="Filter by name or family" emptyText="No installed LoRA matches" />}
  </div>
}

/**
 * The shot's own LoRAs: the edit engine's for its scene drawings and H3's for its takes, with the script's adult LoRAs on top when it
 * shows anyone bare and the workspace allows it.
 */
export function ShotLoras({ shotId }: { shotId: string }) {
  const { session, view, actions } = useScripts()
  const derived = useDerived(shotId)
  const { picture, video } = useLoraPickers(session ? editEngineOf(session) : '')
  const shot = session?.shots.find((one) => one.id === shotId)
  if (!session || !shot || !derived) return null
  const set = (patch: { pictureLoras: LoraChoice[] } | { videoLoras: LoraChoice[] }) => void actions.change({ type: 'shot.update', id: shotId, patch })
  return <div className="space-y-3">
    <LoraList label="Scene drawings" value={shot.pictureLoras ?? []} known={picture.known} options={picture.options} readOnly={false} onChange={(pictureLoras) => set({ pictureLoras })} />
    <LoraList label="Takes" value={shot.videoLoras ?? []} known={video.known} options={video.options} readOnly={false} onChange={(videoLoras) => set({ videoLoras })} />
    {(() => {
      // what the shot runs with beyond its own: the script's adult LoRAs when it shows anyone bare
      const own = new Set([...(shot.pictureLoras ?? []), ...(shot.videoLoras ?? [])].map((one) => one.name))
      const extra = [...derived.loras.picture, ...derived.loras.video].filter((one) => !own.has(one.name))
      const dropped = [...(shot.pictureLoras ?? []), ...(shot.videoLoras ?? [])].filter((one) => one.adult && !view?.adultContent)
      return <>
        {extra.length ? <p className="text-small text-muted-foreground">Also runs with the script&rsquo;s adult LoRAs, since it shows someone bare: {[...new Set(extra.map((one) => picture.known.get(one.name)?.title ?? video.known.get(one.name)?.title ?? one.name))].join(', ')}.</p> : null}
        {dropped.length ? <p className="text-small text-muted-foreground">Adult LoRAs are not used while this workspace&rsquo;s NSFW switch is off.</p> : null}
      </>
    })()}
    <p className="text-small text-muted-foreground">Changing a shot&rsquo;s LoRAs makes its scene drawing and take out of date: recompose the drawing, then rerun.</p>
  </div>
}

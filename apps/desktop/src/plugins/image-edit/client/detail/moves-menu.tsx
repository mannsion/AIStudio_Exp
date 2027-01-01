import * as Popover from '@radix-ui/react-popover'
import { Camera, ChevronDown, Layers, Maximize2, Move, Shirt, Sparkles, Sun, Wand } from 'lucide-react'
import { type FormEvent, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { ToggleChip } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Select } from '~/components/ui/select'
import { Textarea } from '~/components/ui/textarea'
import { usePolicies } from '~/lib/policies/context'
import { CAMERA_ELEVATIONS, CAMERA_VIEWS, type CameraElevation, type QwenMove, type RestageGuide } from '~/lib/image-inference/moves'
import { cn } from '~/lib/utils'
import { FIT_CHOICES } from '~/plugins/image-edit/client/boards/board-dialogs'
import type { DetailReference, DetailRequest } from '~/plugins/image-edit/contracts/detail'
import type { ResizeFit } from '~/plugins/image-edit/contracts/types'

type Kind = 'camera' | 'pose' | 'restage' | 'outfit' | 'relight' | 'extend' | 'next-scene' | 'enhance' | 'resize' | 'decompose'
const KINDS: { kind: Kind; label: string; hint: string; icon: typeof Camera }[] = [
  { kind: 'camera', label: 'Turn the camera', hint: 'Look at the subject from another side', icon: Camera },
  { kind: 'pose', label: 'Pose from…', hint: 'The person takes the pose of a reference', icon: Move },
  { kind: 'restage', label: 'Restage from…', hint: 'A new picture laid out like a reference', icon: Wand },
  { kind: 'outfit', label: 'Outfit from…', hint: 'Dress the person in what a reference shows', icon: Shirt },
  { kind: 'relight', label: 'Relight', hint: 'The same scene in other light', icon: Sun },
  { kind: 'extend', label: 'Extend', hint: 'A new shape, filled in around the picture', icon: Maximize2 },
  { kind: 'next-scene', label: 'Next scene', hint: 'The next moment or camera of the scene', icon: Wand },
  { kind: 'decompose', label: 'Split into RGBA layers', hint: 'Decompose into separate transparent layers', icon: Layers },
  { kind: 'enhance', label: 'Enhance', hint: 'Upscale and restore fine detail', icon: Sparkles },
  { kind: 'resize', label: 'Resize / Crop', hint: 'Scale or crop to a size, no model', icon: Maximize2 },
]
const ELEVATION_LABEL: Record<CameraElevation, string> = { 'eye-level': 'Eye level', elevated: 'Elevated', 'high-angle': 'High angle', 'top-down': 'Top down' }
const GUIDES: { value: RestageGuide; label: string }[] = [
  { value: 'depth', label: 'Depth (the layout of the space)' }, { value: 'canny', label: 'Edges' }, { value: 'lineart', label: 'Line art' },
  { value: 'scribble', label: 'Scribble' }, { value: 'pose', label: 'Pose (the figure)' },
]
const ASPECTS = ['1:1', '4:3', '3:4', '3:2', '2:3', '16:9', '9:16', '21:9']
const ENHANCE_PRESETS = ['2x', '2048', '4096']

function ReferencePick({ references, value, onChange }: { references: readonly DetailReference[]; value: string; onChange: (name: string) => void }) {
  return <Select aria-label="Reference" className="h-8" value={value} onChange={(event) => onChange(event.target.value)}>
    <option value="">{references.length ? 'Choose a reference…' : 'Add a reference first'}</option>
    {references.map((reference) => <option key={reference.id} value={reference.name}>{`{{${reference.name}}}`}{reference.note ? ` · ${reference.note}` : ''}</option>)}
  </Select>
}

/** Twelve positions around the subject, the front at the top, 30° apart clockwise. */
function CameraRing({ value, onChange }: { value: number; onChange: (index: number) => void }) {
  return <div role="radiogroup" aria-label="Camera position" className="relative mx-auto size-40 rounded-full border border-dashed border-border">
    <span className="absolute top-1/2 left-1/2 flex size-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-muted text-[9px] text-muted-foreground">subject</span>
    {CAMERA_VIEWS.map((view, index) => {
      const angle = (index * 30 * Math.PI) / 180
      return <button key={view} type="button" role="radio" aria-checked={value === index} aria-label={view} title={`${view} (${index * 30}°)`} onClick={() => onChange(index)}
        style={{ left: `${50 + 42 * Math.sin(angle)}%`, top: `${50 - 42 * Math.cos(angle)}%` }}
        className={cn('absolute size-6 -translate-x-1/2 -translate-y-1/2 rounded-full border text-[9px] outline-none focus-visible:ring-2 focus-visible:ring-ring',
          value === index ? 'border-primary bg-primary text-primary-foreground' : 'border-border bg-background hover:border-primary/60')}>{index === 0 ? 'F' : index * 30}</button>
    })}
  </div>
}

/** One move's form: it builds the request the page queues. */
function MoveForm({ kind, references, onRun }: { kind: Kind; references: readonly DetailReference[]; onRun: (request: DetailRequest) => void }) {
  const policies = usePolicies()
  const [view, setView] = useState(0)
  const [elevation, setElevation] = useState<CameraElevation>('eye-level')
  const [closeUp, setCloseUp] = useState(false)
  const [from, setFrom] = useState('')
  const [guide, setGuide] = useState<RestageGuide>('depth')
  const [words, setWords] = useState('')
  const [what, setWhat] = useState('')
  const [aspect, setAspect] = useState('16:9')
  const [customSize, setCustomSize] = useState('')
  const [fill, setFill] = useState('')
  const [size, setSize] = useState(kind === 'enhance' ? '2x' : '1024')
  const [fit, setFit] = useState<ResizeFit>('contain')
  const [strength, setStrength] = useState(policies.edit.enhance.strength)
  const [upscaler, setUpscaler] = useState<'photo' | 'art' | 'kandinsky'>('photo')
  const [layers, setLayers] = useState(4)

  const move = (value: QwenMove): DetailRequest => ({ operation: 'move', move: value })
  const built: { request: DetailRequest; ok: boolean } = (() => {
    switch (kind) {
      case 'camera': return { ok: true, request: move({ move: 'camera', view: CAMERA_VIEWS[view]!, ...(elevation === 'eye-level' ? {} : { elevation }), ...(closeUp ? { closeUp } : {}) }) }
      case 'pose': return { ok: Boolean(from), request: move({ move: 'pose', from }) }
      case 'restage': return { ok: Boolean(from && words.trim()), request: move({ move: 'restage', from, guide, prompt: words.trim() }) }
      case 'outfit': return { ok: Boolean(from && what.trim()), request: move({ move: 'outfit', from, what: what.trim() }) }
      case 'relight': return { ok: Boolean(words.trim()), request: move({ move: 'relight', light: words.trim() }) }
      case 'extend': return { ok: true, request: move({ move: 'extend', ...(customSize.trim() ? { size: customSize.trim() } : { aspect }), ...(fill.trim() ? { fill: fill.trim() } : {}) }) }
      case 'next-scene': return { ok: Boolean(words.trim()), request: move({ move: 'next-scene', words: words.trim() }) }
      case 'enhance': return { ok: Boolean(size.trim()), request: { operation: 'enhance', size: size.trim(), strength, upscaler } }
      case 'resize': return { ok: Boolean(size.trim()), request: { operation: 'resize', size: size.trim(), fit } }
      case 'decompose': return { ok: layers >= 2 && layers <= 8, request: { operation: 'decompose', layers, ...(words.trim() ? { prompt: words.trim() } : {}) } }
    }
  })()
  const submit = (event: FormEvent) => { event.preventDefault(); if (built.ok) onRun(built.request) }
  const title = KINDS.find((item) => item.kind === kind)!

  return <form onSubmit={submit} className="space-y-3">
    <p className="text-small text-muted-foreground">{title.hint}.</p>
    {kind === 'camera' ? <>
      <CameraRing value={view} onChange={setView} />
      <p className="text-center text-small">{CAMERA_VIEWS[view]}</p>
      <FormField size="sm" label="Height">
        <Select aria-label="Camera height" className="h-8" value={elevation} onChange={(event) => setElevation(event.target.value as CameraElevation)}>
          {CAMERA_ELEVATIONS.map((item) => <option key={item} value={item}>{ELEVATION_LABEL[item]}</option>)}
        </Select>
      </FormField>
      <label className="flex items-center gap-2 text-small"><input type="checkbox" checked={closeUp} onChange={(event) => setCloseUp(event.target.checked)} className="accent-primary" />Close-up</label>
    </> : null}
    {kind === 'pose' ? <FormField size="sm" label="Take the pose of"><ReferencePick references={references} value={from} onChange={setFrom} /></FormField> : null}
    {kind === 'restage' ? <>
      <FormField size="sm" label="Lay it out like"><ReferencePick references={references} value={from} onChange={setFrom} /></FormField>
      <FormField size="sm" label="Follow its">
        <Select aria-label="Guide" className="h-8" value={guide} onChange={(event) => setGuide(event.target.value as RestageGuide)}>
          {GUIDES.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
        </Select>
      </FormField>
      <FormField size="sm" label="What the new picture shows"><Textarea aria-label="Prompt" rows={3} value={words} onChange={(event) => setWords(event.target.value)} placeholder="A knight in a snowy forest at dawn" /></FormField>
    </> : null}
    {kind === 'outfit' ? <>
      <FormField size="sm" label="Take the outfit from"><ReferencePick references={references} value={from} onChange={setFrom} /></FormField>
      <FormField size="sm" label="What to wear"><Input aria-label="What to wear" value={what} onChange={(event) => setWhat(event.target.value)} placeholder="the jacket and the boots" /></FormField>
    </> : null}
    {kind === 'relight' ? <FormField size="sm" label="The light"><Textarea aria-label="Light" rows={3} value={words} onChange={(event) => setWords(event.target.value)} placeholder="warm low sunset light from the left, long shadows" /></FormField> : null}
    {kind === 'next-scene' ? <FormField size="sm" label="What comes next"><Textarea aria-label="Next scene" rows={3} value={words} onChange={(event) => setWords(event.target.value)} placeholder="The camera pulls back to show the whole street, rain starting" /></FormField> : null}
    {kind === 'extend' ? <>
      <FormField size="sm" label="New shape">
        <div className="flex gap-1.5">
          <Select aria-label="Aspect" className="h-8" containerClassName="w-28" value={aspect} disabled={Boolean(customSize.trim())} onChange={(event) => setAspect(event.target.value)}>
            {ASPECTS.map((item) => <option key={item} value={item}>{item}</option>)}
          </Select>
          <Input aria-label="Or a size" className="h-8" value={customSize} placeholder="or 2048x1152" maxLength={32} onChange={(event) => setCustomSize(event.target.value)} />
        </div>
      </FormField>
      <FormField size="sm" label="What fills the new space"><Input aria-label="Fill" value={fill} onChange={(event) => setFill(event.target.value)} placeholder="Optional: more of the beach" /></FormField>
    </> : null}
    {kind === 'decompose' ? <>
      <FormField size="sm" label={`Layers · ${layers}`} hint="Occlusion-ordered RGBA layers (2 to 8).">
        <input aria-label="Layers" type="range" min={2} max={8} step={1} value={layers} onChange={(event) => setLayers(Number(event.target.value))} className="w-full accent-primary" />
      </FormField>
      <FormField size="sm" label="Layer guidance (optional)">
        <Textarea aria-label="Layer guidance" rows={3} value={words} onChange={(event) => setWords(event.target.value)} placeholder="Optional: describe what sits on each layer (e.g. Layer 1 foreground title, Layer 2 character, Layer 3 background)" />
      </FormField>
    </> : null}
    {kind === 'enhance' || kind === 'resize' ? <>
      <FormField size="sm" label="Size" hint={kind === 'enhance' ? undefined : 'A box (1024x1024), a scale (0.5x) or the longest side (1536).'}>
        <Input aria-label="Size" value={size} maxLength={32} onChange={(event) => setSize(event.target.value)} placeholder="2048x2048, 2x or 4096" />
        {kind === 'enhance' ? <div className="flex gap-1.5 pt-1">
          {ENHANCE_PRESETS.map((preset) => <ToggleChip key={preset} active={size === preset} onClick={() => setSize(preset)}>{preset === '2x' ? '2x' : `${preset} long side`}</ToggleChip>)}
        </div> : null}
      </FormField>
      {kind === 'resize' ? <FormField size="sm" label="When the shape is different">
        <Select aria-label="Fit" className="h-8" value={fit} onChange={(event) => setFit(event.target.value as ResizeFit)}>
          {FIT_CHOICES.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
        </Select>
      </FormField> : null}
      {kind === 'enhance' ? <>
        <FormField size="sm" label="Picture kind">
          <Select aria-label="Upscaler" className="h-8" value={upscaler} onChange={(event) => setUpscaler(event.target.value as 'photo' | 'art' | 'kandinsky')}>
            <option value="photo">Photo</option>
            <option value="art">Art and renders</option>
            <option value="kandinsky">Kandinsky ImageSR 2.0</option>
          </Select>
        </FormField>
        <FormField size="sm" label={upscaler === 'kandinsky' ? `Creativity · ${Math.round(strength * 8)}/8` : `Redraw strength · ${strength.toFixed(2)}`}>
          <input aria-label={upscaler === 'kandinsky' ? 'Creativity' : 'Redraw strength'} type="range" min={0} max={upscaler === 'kandinsky' ? 1 : 0.6} step={upscaler === 'kandinsky' ? 0.125 : 0.05} value={upscaler === 'kandinsky' ? strength : Math.min(strength, 0.6)} onChange={(event) => setStrength(Number(event.target.value))} className="w-full accent-primary" />
        </FormField>
      </> : null}
    </> : null}
    <Button type="submit" size="sm" className="w-full" disabled={!built.ok}>{title.label.replace('…', '')}</Button>
  </form>
}

/** The Moves menu next to Run: pick a move, fill its small form, and its request is queued on the version in view. */
export function MovesMenu({ references, disabled, onRun }: { references: readonly DetailReference[]; disabled: boolean; onRun: (request: DetailRequest, label?: string) => void }) {
  const [open, setOpen] = useState(false)
  const [kind, setKind] = useState<Kind | null>(null)
  return <Popover.Root open={open} onOpenChange={(next) => { setOpen(next); if (!next) setKind(null) }}>
    <Popover.Trigger asChild>
      <Button size="sm" variant="outline" disabled={disabled} title="Moves: camera, pose, outfit, relight, extend, enhance, resize">Moves<ChevronDown className="size-3.5" /></Button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content side="top" align="end" sideOffset={6} collisionPadding={8} className="z-50 max-h-[var(--radix-popover-content-available-height)] w-72 overflow-y-auto rounded-lg border border-border bg-popover p-2 text-popover-foreground shadow-xl outline-none">
        {kind
          ? <div className="space-y-2 p-1">
              <button type="button" onClick={() => setKind(null)} className="text-small text-muted-foreground underline-offset-2 hover:underline">← All moves</button>
              <MoveForm key={kind} kind={kind} references={references} onRun={(request) => { onRun(request); setOpen(false); setKind(null) }} />
            </div>
          : <ul className="space-y-0.5">
              {KINDS.map((item) => <li key={item.kind}>
                <button type="button" onClick={() => setKind(item.kind)} className="flex w-full items-start gap-2 rounded-md px-2 py-1.5 text-left outline-none hover:bg-accent focus-visible:bg-accent">
                  <item.icon className="mt-0.5 size-3.5 shrink-0 text-muted-foreground" />
                  <span className="min-w-0"><span className="block text-ui font-medium">{item.label}</span><span className="block text-[11px] text-muted-foreground">{item.hint}</span></span>
                </button>
              </li>)}
            </ul>}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

import { useQueryClient } from '@tanstack/react-query'
import { ChevronDown, ChevronUp, CornerDownRight, LoaderCircle, Maximize2, Pencil, PaintBucket, Scaling, Sparkles, X } from 'lucide-react'
import { useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Select } from '~/components/ui/select'
import { Tabs, type TabItem } from '~/components/ui/tabs'
import { Textarea } from '~/components/ui/textarea'
import { plural } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { usePluginRemembered } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import { editBoardQuery, editStackQuery, runEditWork } from '~/plugins/image-edit/client/api'
import type { EditRequest, EditThen, EditVersion, ResizeFit } from '~/plugins/image-edit/contracts/types'

type Mode = 'edit' | 'fill' | 'resize' | 'enhance'
const MODES: TabItem<Mode>[] = [
  { id: 'edit', label: 'Edit', icon: Pencil },
  { id: 'fill', label: 'Fill', icon: PaintBucket },
  { id: 'resize', label: 'Resize', icon: Scaling },
  { id: 'enhance', label: 'Enhance', icon: Sparkles },
]
const COUNT_ITEMS: TabItem[] = [1, 2, 4, 8].map((value) => ({ id: String(value), label: String(value) }))
const SHAPE_ITEMS: TabItem[] = ['1:1', '4:3', '3:2', '16:9', '9:16'].map((value) => ({ id: value, label: value }))
const ENHANCE_SIZE_ITEMS: TabItem[] = [...['2x', '2048', '4096'].map((value) => ({ id: value, label: value })), { id: 'custom', label: 'Custom' }]
const THEN: { id: EditThen; label: string }[] = [
  { id: 'none', label: 'Keep it as a version' },
  { id: 'pick', label: 'Pick it' },
  { id: 'original', label: 'Make it the original' },
  { id: 'replace', label: 'Replace the original' },
]
// an enhancement is kept apart as an improved version unless it becomes the original; it is never picked
const ENHANCE_THEN: { id: EditThen; label: string }[] = [
  { id: 'none', label: 'Keep as an improved version' },
  { id: 'original', label: 'Make it the original' },
  { id: 'replace', label: 'Replace the original' },
]
const UPSCALERS: TabItem<'photo' | 'art' | 'kandinsky'>[] = [
  { id: 'photo', label: 'Photo' },
  { id: 'art', label: 'Art & renders' },
  { id: 'kandinsky', label: 'Kandinsky SR' },
]
const FITS: { id: ResizeFit; label: string }[] = [
  { id: 'contain', label: 'Fit inside' },
  { id: 'crop', label: 'Crop to fill' },
  { id: 'stretch', label: 'Stretch' },
]

/**
 * What can be done to the version in front: Edit (an instruction, 1 to 8 variations), Fill (a new shape the engine fills),
 * Resize (plain scaling) and Enhance (model upscale, then a light redraw). Each queues new versions of the stack at once.
 * `from` is the version they start from (the pick unless "Use as start" chose another).
 */
export function QuickActions({ boardId, stackId, from, fromIsPick, improved, compact = false, onResetFrom }: {
  boardId: string
  stackId: string
  from: EditVersion | null
  fromIsPick: boolean
  /** The square is small: the form starts folded to its row of actions, so the versions keep the room. */
  compact?: boolean
  /** Improved versions the stack has (complete or on their way): queuing anything but an improved enhancement removes them. */
  improved: number
  onResetFrom(): void
}) {
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const [mode, setMode] = usePluginRemembered('edit.quick.mode', 'edit')
  // folded or not as the user left it in this square; until then folded when the square is small
  const [unfolded, setUnfolded] = useState<boolean | null>(null)
  const open = unfolded ?? !compact
  const [then, setThen] = usePluginRemembered('edit.quick.then', 'none')
  const active = (MODES.some((item) => item.id === mode) ? mode : 'edit') as Mode
  const pickMode = (id: Mode) => { setMode(id); setUnfolded(true) }
  const pickCount = (id: string) => setCount(Number(id))

  const [upscaler, setUpscaler] = usePluginRemembered('edit.quick.upscaler', 'photo')
  const [instruction, setInstruction] = useState('')
  const [count, setCount] = useState(1)
  const [shape, setShape] = useState('16:9')
  const [resizeSize, setResizeSize] = useState('')
  const [fit, setFit] = useState<ResizeFit>('contain')
  const [enhanceSize, setEnhanceSize] = useState('2048')
  const [customSize, setCustomSize] = useState('')
  const [strength, setStrength] = useState<number>(policies.edit.enhance.strength)
  const { busy, error, run: perform } = useAction()

  const thens = active === 'enhance' ? ENHANCE_THEN : THEN
  const thenValue = (thens.some((item) => item.id === then) ? then : 'none') as EditThen
  const upscalerValue: 'photo' | 'art' | 'kandinsky' = upscaler === 'art' ? 'art' : upscaler === 'kandinsky' ? 'kandinsky' : 'photo'
  // only an enhancement that stays improved leaves the other improved versions alone
  const removes = improved > 0 && !(active === 'enhance' && thenValue === 'none')

  const ready = Boolean(from) && from?.status === 'complete'
  const size = enhanceSize === 'custom' ? customSize.trim() : enhanceSize
  const canRun = ready && !busy && (active === 'edit' ? instruction.trim() !== '' : active === 'fill' ? instruction.trim() !== '' : active === 'resize' ? resizeSize.trim() !== '' : size !== '')

  function run() {
    if (!from || !canRun) return
    const text = instruction.trim()
    const requests: { request: EditRequest; label?: string }[] = active === 'edit'
      ? Array.from({ length: count }, (_, index) => ({ request: { operation: 'edit', instruction: text, seed: null } as EditRequest, label: count > 1 ? `${text.slice(0, 70)} · ${index + 1}` : undefined }))
      : active === 'fill' ? [{ request: { operation: 'fill', instruction: text, size: shape, seed: null } }]
      : active === 'resize' ? [{ request: { operation: 'resize', size: resizeSize.trim(), fit } }]
      : [{ request: { operation: 'enhance', size, fit, strength, upscaler: upscalerValue } }]
    void perform(async () => {
      await runEditWork({ data: { boardId, work: requests.map(({ request, label }) => ({ stackId, from: from.id, request, then: thenValue, ...(label ? { label } : {}) })) } })
      if (active === 'edit' || active === 'fill') setInstruction('')
      // the new versions show at once; file events keep them current after
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: editStackQuery(boardId, stackId).queryKey }),
        queryClient.invalidateQueries({ queryKey: editBoardQuery(boardId).queryKey }),
      ])
    })
  }

  return <div className="shrink-0 space-y-2 border-t border-border bg-muted/30 p-3">
    <div className="flex flex-wrap items-center gap-2">
      <Tabs ariaLabel="What to do" variant="segmented" value={active} items={MODES} onChange={pickMode} />
      <Button size="icon-sm" variant="ghost" aria-expanded={open} aria-label={open ? 'Fold the form' : 'Unfold the form'} title={open ? 'Fold' : 'Unfold'} onClick={() => setUnfolded(!open)}>{open ? <ChevronDown className="size-3.5" /> : <ChevronUp className="size-3.5" />}</Button>
      <span className="flex min-w-0 flex-1 items-center justify-end gap-1.5 text-small text-muted-foreground">
        <CornerDownRight className="size-3.5 shrink-0" />
        <span className="truncate" title={from?.label}>From {from ? from.label : 'a finished version'}{fromIsPick ? ' (the pick)' : ''}</span>
        {!fromIsPick ? <Button size="icon-sm" variant="ghost" aria-label="Start from the pick again" title="Start from the pick again" onClick={onResetFrom}><X className="size-3.5" /></Button> : null}
      </span>
    </div>

    {open ? <>
    {active === 'edit' || active === 'fill'
      ? <Textarea
          value={instruction}
          onChange={(event) => setInstruction(event.target.value)}
          onKeyDown={(event) => { if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); run() } }}
          placeholder={active === 'edit' ? 'What to change, e.g. "Make the jacket red. Keep the face and the background."' : 'What goes in the new space, e.g. "More of the street, the same light."'}
          className="min-h-16 resize-none"
          rows={2}
        />
      : null}

    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-small">
      {active === 'edit'
        ? <label className="flex items-center gap-2">Variations <Tabs ariaLabel="Variations" variant="segmented" items={COUNT_ITEMS} value={String(count)} onChange={pickCount} /></label>
        : null}
      {active === 'fill'
        ? <label className="flex items-center gap-2">Shape <Tabs ariaLabel="Shape" variant="segmented" items={SHAPE_ITEMS} value={shape} onChange={setShape} /></label>
        : null}
      {active === 'resize'
        ? <>
            <label className="flex items-center gap-2">Size <Input value={resizeSize} onChange={(event) => setResizeSize(event.target.value)} placeholder="2048x2048, 2x, 4096" className="h-7 w-44" /></label>
            <label className="flex items-center gap-2">Shape <Select containerClassName="w-36" className="h-7" value={fit} onChange={(event) => setFit(event.target.value as ResizeFit)}>{FITS.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</Select></label>
          </>
        : null}
      {active === 'enhance'
        ? <>
            <label className="flex items-center gap-2">Size <Tabs ariaLabel="Enhance size" variant="segmented" items={ENHANCE_SIZE_ITEMS} value={enhanceSize} onChange={setEnhanceSize} /></label>
            {enhanceSize === 'custom' ? <Input value={customSize} onChange={(event) => setCustomSize(event.target.value)} placeholder="3072x2048" className="h-7 w-32" aria-label="Custom size" /> : null}
            <label className="flex items-center gap-2">Shape <Select containerClassName="w-36" className="h-7" value={fit} onChange={(event) => setFit(event.target.value as ResizeFit)}>{FITS.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</Select></label>
            <label className="flex items-center gap-2" title="The upscale model: Photo for photographs, Art & renders for illustrations, anime and 3D renders.">Upscaler <Tabs ariaLabel="Upscaler" variant="segmented" items={UPSCALERS} value={upscalerValue} onChange={setUpscaler} /></label>
            <label className="flex items-center gap-2" title="How much fine detail is redrawn after the upscale. 0 keeps the upscale as it is.">
              {upscalerValue === 'kandinsky' ? 'Creativity' : 'Redraw'}
              <input type="range" min={0} max={upscalerValue === 'kandinsky' ? 1 : 0.6} step={upscalerValue === 'kandinsky' ? 0.125 : 0.05} value={upscalerValue === 'kandinsky' ? strength : Math.min(strength, 0.6)} onChange={(event) => setStrength(Number(event.target.value))} className="w-28 accent-primary" />
              <span className="w-8 tabular-nums">{upscalerValue === 'kandinsky' ? `${Math.round(strength * 8)}/8` : strength.toFixed(2)}</span>
            </label>
          </>
        : null}
      <label className="flex items-center gap-2">After
        <Select containerClassName="w-48" className="h-7" value={thenValue} onChange={(event) => setThen(event.target.value)}>{thens.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</Select>
      </label>
      <span className="flex-1" />
      <Button size="sm" disabled={!canRun} onClick={() => run()} className={cn(busy && 'cursor-wait')}>
        {busy ? <LoaderCircle className="size-3.5 animate-spin" /> : <Maximize2 className="size-3.5" />}
        {active === 'edit' ? (count > 1 ? `Queue ${count} edits` : 'Queue edit') : active === 'fill' ? 'Queue fill' : active === 'resize' ? 'Queue resize' : 'Queue enhance'}
      </Button>
    </div>
    </> : null}
    {removes ? <p className="text-small text-amber-700 dark:text-amber-300">Queuing this removes {plural(improved, 'improved version')}.</p> : null}
    <ErrorLine variant="inline" message={error} />
  </div>
}

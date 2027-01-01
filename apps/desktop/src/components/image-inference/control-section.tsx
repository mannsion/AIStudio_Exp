import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ChevronRight, Download, LoaderCircle, Upload } from 'lucide-react'
import { useRef } from 'react'
import { ModelProgressRow } from '~/components/models-gate/model-progress'
import { Button } from '~/components/ui/button'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '~/components/ui/collapsible'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import { Textarea } from '~/components/ui/textarea'
import { useEngines } from '~/lib/catalog/context'
import { resources } from '~/lib/events/resources'
import { controlModelsStatus } from '~/lib/image-inference/api'
import { type ControlDraft, PREPROCESS_TYPES } from '~/lib/image-inference/control-draft'
import { cn } from '~/lib/utils'
import { useRememberedBool } from '~/store/app-store'
import { ErrorLine } from '~/components/ui/alert'

/**
 * The Control section of an image form: ControlNet off by default. A type (the engine's), a source (a
 * picture of the session, preprocessed into the control image by default, or "Pose (JSON)"), how strongly and over which
 * part of the steps it steers; while the engine's control models are not in weightroom, a "Prepare control models" state.
 * `pictures` are the session's images to choose from, `onUpload` brings in a new one and returns its id. Its open state
 * is remembered per `id`. The form state is a ControlDraft (control-draft.ts: `controlFromDraft` makes the request's control).
 */
export type ControlPicture = { id: string; label: string }

export function ControlSection({ id, engineId, value, onChange, pictures, onUpload }: {
  id: string; engineId: string; value: ControlDraft; onChange: (next: ControlDraft) => void; pictures: readonly ControlPicture[]
  onUpload?: (file: File) => Promise<string>
}) {
  const control = useEngines().imageEngine(engineId).control
  const [open, setOpen] = useRememberedBool(`image-inference.${id}.control-open`, false)
  const upload = useRef<HTMLInputElement>(null)
  const set = (patch: Partial<ControlDraft>) => onChange({ ...value, ...patch })
  const preprocessable = PREPROCESS_TYPES.includes(value.type)
  const types = control?.types ?? []
  return <Collapsible open={open} onOpenChange={setOpen} className="rounded-md border border-border">
    <CollapsibleTrigger className="flex w-full items-center gap-2 px-3 py-2 text-ui font-medium">
      <ChevronRight className={cn('size-3.5 transition-transform', open && 'rotate-90')} />
      Control
      <span className="ml-auto text-small font-normal text-muted-foreground">{!control ? 'Not available for this engine' : value.on ? value.type : 'Off'}</span>
    </CollapsibleTrigger>
    <CollapsibleContent className="space-y-3 border-t border-border px-3 py-3">
      {!control ? <p className="text-small text-muted-foreground">This engine has no ControlNet.</p> : <>
        <label className="flex items-center gap-2 text-ui"><Switch checked={value.on} onCheckedChange={(on) => set({ on })} />Steer the image with a control picture</label>
        {value.on ? <>
          <div className="grid grid-cols-2 gap-3">
            <label className="space-y-1 text-small text-muted-foreground">Type
              <Select value={value.type} onChange={(event) => set({ type: event.target.value as ControlDraft['type'], source: event.target.value === 'pose' ? value.source : 'image' })}>
                {types.map((type) => <option key={type} value={type}>{type}</option>)}
              </Select>
            </label>
            <label className="space-y-1 text-small text-muted-foreground">Source
              <Select value={value.source} onChange={(event) => set({ source: event.target.value as ControlDraft['source'] })}>
                <option value="image">Picture</option>
                {value.type === 'pose' ? <option value="pose">Pose (JSON)</option> : null}
              </Select>
            </label>
          </div>
          {value.source === 'image' ? <div className="space-y-2">
            <div className="flex items-center gap-2">
              <Select value={value.pictureId} onChange={(event) => set({ pictureId: event.target.value })} aria-label="Control picture">
                <option value="">Choose a picture of this session…</option>
                {pictures.map((picture) => <option key={picture.id} value={picture.id}>{picture.label}</option>)}
              </Select>
              {onUpload ? <>
                <input ref={upload} type="file" accept="image/*" className="hidden" onChange={async (event) => {
                  const file = event.target.files?.[0]
                  event.target.value = ''
                  if (file) set({ pictureId: await onUpload(file) })
                }} />
                <Button type="button" size="xs" variant="outline" onClick={() => upload.current?.click()}><Upload className="size-3" />Upload</Button>
              </> : null}
            </div>
            <label className="flex items-center gap-2 text-small text-muted-foreground">
              <Switch checked={value.preprocess && preprocessable} disabled={!preprocessable} onCheckedChange={(preprocess) => set({ preprocess })} />
              Preprocess: make the {value.type} control image from the picture{preprocessable ? '' : ' (not available for this type: the picture is used as it is)'}
            </label>
          </div> : <Textarea value={value.poseText} onChange={(event) => set({ poseText: event.target.value })} rows={5} spellCheck={false}
            placeholder='{"canvas_width": 1024, "canvas_height": 1024, "people": [{"pose_keypoints_2d": [ … ]}]}' className="font-mono text-small" />}
          <Range label="Strength" min={0} max={2} step={0.05} value={value.strength} onChange={(strength) => set({ strength })} />
          <Range label="Starts at" min={0} max={1} step={0.05} value={value.start} onChange={(start) => set({ start })} />
          <Range label="Ends at" min={0} max={1} step={0.05} value={value.end} onChange={(end) => set({ end })} />
          <PrepareControlModels engineId={engineId} />
        </> : null}
      </>}
    </CollapsibleContent>
  </Collapsible>
}

function Range({ label, min, max, step, value, onChange }: { label: string; min: number; max: number; step: number; value: number; onChange: (value: number) => void }) {
  return <label className="grid grid-cols-[6rem_1fr_3rem] items-center gap-2 text-small text-muted-foreground">
    {label}
    <input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} className="accent-primary" />
    <span className="text-right tabular-nums">{value.toFixed(2)}</span>
  </label>
}

/** The engine's control model and the shared preprocessors in weightroom: their state, and a button that downloads what is missing. */
function PrepareControlModels({ engineId }: { engineId: string }) {
  const queryClient = useQueryClient()
  const queryKey = ['control-models', engineId]
  const status = useQuery({ queryKey, retry: false, meta: { reads: [resources.weightroom] }, queryFn: () => controlModelsStatus({ data: { engine: engineId, start: false } }) })
  const start = useMutation({
    mutationFn: () => controlModelsStatus({ data: { engine: engineId, start: true } }),
    onSuccess: (models) => queryClient.setQueryData(queryKey, models),
  })
  const models = status.data
  const error = start.error ?? status.error
  if (models && models.every((model) => model.state === 'present')) return null
  return <div className="space-y-2 rounded-md border border-border bg-muted/30 px-3 py-2">
    {models ? models.map((model) => <ModelProgressRow key={model.key} model={model} />) : <p className="flex items-center gap-2 text-small text-muted-foreground"><LoaderCircle className="size-3.5 animate-spin" />Looking for the control models in weightroom…</p>}
    {models?.some((model) => model.state === 'missing' || model.state === 'failed')
      ? <Button type="button" size="xs" variant="outline" disabled={start.isPending} onClick={() => start.mutate()}><Download className="size-3" />Prepare control models</Button>
      : null}
    <ErrorLine variant="inline" message={error?.message} />
    <p className="text-small text-muted-foreground">A run with control also prepares them by itself, and waits for the download.</p>
  </div>
}

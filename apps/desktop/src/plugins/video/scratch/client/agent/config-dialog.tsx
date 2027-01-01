import { useQuery } from '@tanstack/react-query'
import { Settings2 } from 'lucide-react'
import { useCallback, useEffect, useId, useMemo, useState, type ReactNode } from 'react'
import type { AgentPanelCommand } from '~/components/agent-chat/agent-panel'
import { H3SettingsPanel, LoraStackEditor, stepsInput, type H3ModeInfo, type H3SettingsValue } from '~/components/h3-settings'
import { markUserEdit } from '~/components/bit'
import { FormField } from '~/components/forms/field'
import { SecondPassField } from '~/components/image-inference/second-pass-field'
import { FacePassField } from '~/components/image-inference/face-pass-field'
import { SamplerSelect } from '~/components/image-inference/sampler-select'
import { SizePicker, type SizeOption } from '~/components/image-inference/size-picker'
import { ErrorLine } from '~/components/ui/alert'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { LoadingLine } from '~/components/ui/empty-state'
import { Modal } from '~/components/ui/modal'
import { NumberBox } from '~/components/ui/number-input'
import { Progress } from '~/components/ui/progress'
import { Segmented } from '~/components/ui/segmented'
import { Select } from '~/components/ui/select'
import { Tabs, type TabItem } from '~/components/ui/tabs'
import { Textarea } from '~/components/ui/textarea'
import { agentInspector } from '~/lib/agents/inspect-api'
import { agentModelQuery } from '~/lib/agents/api'
import { useEngines } from '~/lib/catalog/context'
import { errorMessage, plural } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { parseSizeText, sizeText } from '~/lib/image-inference/size-text'
import { setupField } from '~/lib/picture-setup/fields'
import { usePluginHost } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import { H3_MAX_PIXELS, H3_MULTIPLE, H3_SECONDS, h3FitSize } from '~/lib/video/h3'
import { limitsWhy, secondsLabel, useVideoLimits } from '~/lib/video/h3-limits'
import type { H3Aspect } from '~/lib/video/types'
import type { CheckpointState, ScratchCheckpoint, ScratchLook, ScratchMode, ScratchSession, ScratchVideo, ScratchView } from '../../contracts/types'
import { scratchCheckpointQuery, scratchLookOptionsQuery, scratchModesQuery, scratchVideoOptionsQuery } from '../api'
import { scratchCalls } from '../calls'
import { VIDEO_PROFILE, useCurrentScratchId, useScratchPart, useScratchSession } from './scratch-session'

const VIDEO_ENGINE = 'minimax-h3'
type Tab = 'video' | 'pictures' | 'agent'
const TABS: readonly TabItem<Tab>[] = [{ id: 'video', label: 'Video' }, { id: 'pictures', label: 'Pictures' }, { id: 'agent', label: 'Agent' }]
const ASPECTS: { id: ScratchVideo['aspect']; label: string }[] = [
  { id: 'auto', label: 'Auto (follows the first picture)' }, { id: '16:9', label: '16:9 wide' }, { id: '9:16', label: '9:16 tall' }, { id: '1:1', label: '1:1 square' },
  { id: '4:3', label: '4:3' }, { id: '3:4', label: '3:4' }, { id: '21:9', label: '21:9 cinema' }, { id: '3:2', label: '3:2' }, { id: '2:3', label: '2:3' }, { id: 'custom', label: 'Custom size' },
]
/** The listed canvas shapes of the size picker (Auto and Custom are its own choices). */
const ASPECT_OPTIONS: readonly SizeOption[] = ASPECTS.filter((item) => item.id !== 'auto' && item.id !== 'custom').map((item) => ({ label: item.label, value: item.id }))
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/** The keys of `next` that differ from `base`: a part saves only what the user changed, so a change Bit made meanwhile is not undone. */
function changedKeys<T extends Record<string, unknown>>(base: T, next: T): Partial<T> {
  const out: Partial<T> = {}
  for (const key of Object.keys(next) as (keyof T)[]) if (!same(base[key], next[key])) out[key] = next[key]
  return out
}

/** Scratch's modes as the shared mode cards list them: one file line per checkpoint the mode needs (first/last frame and reference). */
function cardsOf(modes: ScratchMode[] | undefined): H3ModeInfo[] | undefined {
  return modes?.map((mode) => ({
    id: mode.id, label: mode.label, description: mode.description,
    steps: { frames: { draft: mode.steps.frames, final: mode.steps.frames } },
    attention: 'kitchen', sparse: null,
    files: (['frames', 'references'] as const).map((task) => ({
      title: task === 'frames' ? 'First and last frame model' : 'Reference model',
      state: mode.files[task] === 'ready' ? 'present' : mode.files[task],
      progress: mode.files[task] === 'downloading' && mode.progress !== null ? { bytesDone: Math.round(mode.progress * 1000), bytesTotal: 1000 } : null,
      error: null,
    })),
  }))
}

/**
 * The clip defaults: canvas (aspect or a custom size), the string's length (every row runs it, as the toolbar sets it; a
 * change changes every row), seed and variations.
 */
function ClipDefaults({ video, onChange, variationsMax }: { video: ScratchVideo; onChange: (change: Partial<ScratchVideo>) => void; variationsMax: number }) {
  const id = useId()
  const limits = useVideoLimits()
  // the canvas is one size text: an aspect, a custom size, or none (Auto, which follows the first picture)
  const canvas = video.aspect === 'auto' ? null : video.aspect === 'custom' ? sizeText(video.size) : video.aspect
  const pickCanvas = (value: string | null) => {
    const parsed = parseSizeText(value)
    if (!parsed) onChange({ aspect: 'auto' })
    else if (parsed.kind === 'aspect') onChange({ aspect: value as H3Aspect })
    else onChange({ aspect: 'custom', size: { width: parsed.width, height: parsed.height } })
  }
  return <div className="space-y-4 border-t border-border pt-4">
    <span className="block text-small font-semibold">Clip defaults</span>
    <div className="grid gap-4 sm:grid-cols-2">
      <FormField size="sm" label="Aspect">
        <SizePicker ariaLabel="Aspect" value={canvas} onChange={pickCanvas} options={ASPECT_OPTIONS} auto="Auto (follows the first picture)" allowCustom current={video.size}
          multiple={H3_MULTIPLE} min={256} areaLimit={H3_MAX_PIXELS} />
      </FormField>
      <FormField size="sm" label="Canvas size" hint="Fast draws the long edge at 1216 (16:9 is 1216×704): about 15% faster than Full, 1344 (16:9 is 1344×768). A change applies to takes made after it.">
        <Segmented label="Canvas size" value={video.edge === 'fast' ? 'fast' : 'full'} options={[{ value: 'fast', label: 'Fast' }, { value: 'full', label: 'Full' }]} onChange={(edge) => onChange({ edge })} />
      </FormField>
      <FormField size="sm" label="Length of every row (seconds)" hint={`${H3_SECONDS.min}–${secondsLabel(limits.maxSeconds)}; snapped to H3's frame grid. ${limitsWhy(limits)} Every row runs it: a change changes every row, and takes already made keep their length.`}>
        <NumberBox ariaLabel="Length of every row (seconds)" value={video.seconds} min={H3_SECONDS.min} max={Number(limits.maxSeconds.toFixed(2))} step={0.5} className="w-28"
          onCommit={(seconds) => onChange({ seconds })} />
      </FormField>
    </div>
    <div className="grid gap-4 sm:grid-cols-2">
      <FormField size="sm" label="Seed" htmlFor={`${id}-seed`} hint="Empty: a new seed every take.">
        <NumberBox allowEmpty integer id={`${id}-seed`} ariaLabel="Seed" placeholder="Random" value={video.seed} min={0} className="w-40" onCommit={(seed) => onChange({ seed })} />
      </FormField>
      <FormField size="sm" label="Variations" hint={`Takes one Render queues, each with its own seed (up to ${variationsMax}).`}>
        <NumberBox ariaLabel="Variations" value={video.variations} min={1} max={variationsMax} integer className="w-28" onCommit={(variations) => onChange({ variations })} />
      </FormField>
    </div>
  </div>
}

/** Formats that run as their INT8 ConvRot copy, made once beside the weights. */
const CONVERTED_FORMATS = new Set<ScratchCheckpoint['format']>(['bf16', 'fp16', 'fp8'])
const needsCopy = (checkpoint: ScratchCheckpoint | undefined) => Boolean(checkpoint && CONVERTED_FORMATS.has(checkpoint.format) && !checkpoint.converted)
const TASK_WORDS = { frames: 'first/last-frame', references: 'reference' } as const

/** Where a chosen checkpoint stands before it runs (asking starts its INT8 copy): the copy being made (with a bar), ready, running as it is, or not installed. */
function CheckpointStateLine({ name }: { name: string }) {
  const state = useQuery(scratchCheckpointQuery(name)).data as CheckpointState | undefined
  if (!state) return <LoadingLine what="the checkpoint" className="text-[11px]" />
  if (state.state === 'converting') {
    const percent = state.progress === null ? null : Math.round(state.progress * 100)
    return <div className="space-y-1 text-[11px] text-sky-600 dark:text-sky-400">
      <p>Converting {state.title} to INT8…{percent !== null ? ` ${percent}%` : ''}</p>
      <Progress fraction={state.progress} size="sm" label={`Converting ${state.title}`} />
    </div>
  }
  if (state.state === 'ready') return <p className="text-[11px] text-emerald-600 dark:text-emerald-400">Ready: runs as {state.runs}</p>
  if (state.state === 'as-is') return <p className="text-[11px] text-muted-foreground">Runs as it is: {state.reason}</p>
  return <p className="text-[11px] text-destructive">Not installed</p>
}

/** One task's checkpoint picker: the mode's own, the installed checkpoints made for the task first, then the others. */
function CheckpointPicker({ task, label, value, mode, checkpoints, steps, onChange }: {
  task: 'frames' | 'references'; label: string; value: string | null; mode: ScratchMode | undefined; checkpoints: ScratchCheckpoint[] | undefined; steps: number | null; onChange: (name: string | null) => void
}) {
  const own = checkpoints?.filter((item) => item.task === task) ?? []
  const other = checkpoints?.filter((item) => item.task !== task) ?? []
  const chosen = checkpoints?.find((item) => item.name === value)
  const id = useId()
  const describe = (item: ScratchCheckpoint, mark = false) => `${item.title || item.name} · ${item.format}${item.turbo ? ' · turbo' : ''}${mark ? ` · ${item.task === null ? 'task not stated' : `made for ${TASK_WORDS[item.task]}`}` : ''}`
  return <FormField size="sm" label={label} htmlFor={id}>
    <Select id={id} value={value ?? ''} disabled={!checkpoints} onChange={(event) => onChange(event.target.value === '' ? null : event.target.value)}>
      <option value="">The mode's own{mode ? ` (${mode.label})` : ''}</option>
      {value && !chosen && checkpoints ? <option value={value}>{value} (not installed)</option> : null}
      {own.length ? <optgroup label={`Made for ${TASK_WORDS[task]}`}>{own.map((item) => <option key={item.name} value={item.name}>{describe(item)}</option>)}</optgroup> : null}
      {other.length ? <optgroup label="Other H3 checkpoints">{other.map((item) => <option key={item.name} value={item.name}>{describe(item, true)}</option>)}</optgroup> : null}
    </Select>
    {value ? <div className="mt-1.5 space-y-1 rounded-md border border-border bg-muted/20 px-2.5 py-1.5">
      {chosen ? <>
        <p className="flex flex-wrap items-center gap-1.5 text-small">
          <span className="font-medium">{chosen.title || chosen.name}</span>
          <Badge className="uppercase">{chosen.format}</Badge>
          {chosen.turbo ? <Badge tone="warn">turbo</Badge> : null}
          {chosen.nsfw ? <Badge tone="bad">NSFW</Badge> : null}
        </p>
        {chosen.notes.length ? <ul className="list-disc pl-4 text-[11px] text-muted-foreground">{chosen.notes.map((note) => <li key={note}>{note}</li>)}</ul> : null}
        {chosen.steps !== null ? <p className="text-[11px] text-muted-foreground">{steps !== null ? `Steps are set to ${steps}; its own are ${chosen.steps}.` : `Runs at ${chosen.steps} steps unless you set steps.`}</p> : null}
      </> : null}
      <CheckpointStateLine name={value} />
    </div> : null}
  </FormField>
}

/** The checkpoints a task loads in place of the mode's own (installed H3 models from Civitai or the Hub), above the LoRAs. */
function CheckpointsSection({ video, mode, checkpoints, error, onChange }: {
  video: ScratchVideo; mode: ScratchMode | undefined; checkpoints: ScratchCheckpoint[] | undefined; error: unknown; onChange: (change: Partial<ScratchVideo>) => void
}) {
  const set = (task: 'frames' | 'references') => (name: string | null) => onChange({ checkpoints: { ...video.checkpoints, [task]: name } })
  return <div className="space-y-3 border-t border-border pt-4">
    <span className="block text-small font-semibold">Checkpoints</span>
    <p className="text-[11px] text-muted-foreground">A checkpoint replaces the mode's model for that task. A bf16, fp16 or fp8 file runs as its INT8 copy, made once: it starts as soon as you pick the file and is kept for every later take.</p>
    <CheckpointPicker task="frames" label="First/last-frame model (FL2VA): every row" value={video.checkpoints.frames} mode={mode} checkpoints={checkpoints} steps={video.steps} onChange={set('frames')} />
    {error ? <ErrorLine variant="banner" message={errorMessage(error)} /> : null}
  </div>
}

/** The Video tab: the checkpoints, the shared H3 settings on the session's video values, the style embeddings (they go in the draft's words) and the clip defaults. */
function VideoTab({ video, onChange }: {
  video: ScratchVideo; onChange: (change: Partial<ScratchVideo>) => void
}) {
  const policies = usePolicies()
  const [start, setStart] = useState<string | null>(null)
  const modes = useQuery({
    ...scratchModesQuery(start),
    refetchInterval: (query) => (query.state.data as ScratchMode[] | undefined)?.some((mode) => mode.files.frames === 'downloading' || mode.files.references === 'downloading') ? 1500 : false,
  })
  const options = useQuery(scratchVideoOptionsQuery())
  const sound = video.sound ?? { pass: 'auto' as const, steps: 8, denoise: 0.7 }
  const putSound = (next: typeof sound) => onChange({ sound: next })
  const value: H3SettingsValue = {
    mode: video.mode, steps: video.steps, sampler: video.sampler, scheduler: video.scheduler, shift: video.shift, attention: video.attention,
    sparse: video.sparse, refDetail: video.refDetail, loras: video.loras,
  }
  const change = (patch: Partial<H3SettingsValue>) => {
    const { embeddings: _embeddings, quality: _quality, ...rest } = patch
    if (Object.keys(rest).length) onChange(rest)
  }
  return <div className="space-y-4">
    <CheckpointsSection video={video} mode={modes.data?.find((item) => item.id === video.mode)} checkpoints={options.data?.checkpoints} error={options.error} onChange={onChange} />
    <H3SettingsPanel value={value} onChange={change} modes={cardsOf(modes.data)} modesError={modes.error ? <ErrorLine variant="banner" message={errorMessage(modes.error)} /> : null}
      onDownload={setStart} loraOptions={options.data} followLoras
      loraHint="Applied after the mode's own. Installed H3 LoRAs only."
      error={options.error ? <ErrorLine variant="banner" message={errorMessage(options.error)} /> : null} />
    <div className="grid gap-4 sm:grid-cols-3">
      <FormField size="sm" label="Sound pass" htmlFor="scratch-video-sound" hint="Turbo and concept LoRAs wreck the sound (hum). The pass freezes the picture and re-draws only the sound on the base model without LoRAs. Auto: when the take used a LoRA beyond the mode's own.">
        <Select id="scratch-video-sound" value={sound.pass} onChange={(event) => putSound({ ...sound, pass: event.target.value as 'auto' | 'on' | 'off' })}>
          <option value="auto">Auto</option>
          <option value="on">On</option>
          <option value="off">Off</option>
        </Select>
      </FormField>
      <FormField size="sm" label="Sound steps">
        <NumberBox ariaLabel="Sound steps" value={sound.steps} min={1} max={50} integer className="w-28" onCommit={(steps) => putSound({ ...sound, steps })} />
      </FormField>
      <FormField size="sm" label="Sound denoise">
        <NumberBox ariaLabel="Sound denoise" value={sound.denoise} min={0.05} max={1} step={0.05} className="w-28" onCommit={(denoise) => putSound({ ...sound, denoise })} />
      </FormField>
    </div>
    <ClipDefaults video={video} onChange={onChange} variationsMax={policies.video.scratch.variationsMax} />
  </div>
}

/** The picture sizes besides the model's own: H3's canvas of the shape times these. */
const SCALES = [1, 1.5, 2] as const

/**
 * One picture role (pictures made here, or edits): the engine, its model, LoRA stack, steps, sampler, scheduler, CFG and negative
 * prompt as every /config sets them, and for pictures their size (`canvas`: the clip's, for the labels) and passes.
 */
function LookTab({ role, look, engines, canvas, onChange }: {
  role: 'pictures' | 'edits'; look: ScratchLook; engines: { id: string; label: string }[]; canvas: { width: number; height: number }; onChange: (look: ScratchLook) => void
}) {
  const options = useQuery({ ...scratchLookOptionsQuery(look.engine), enabled: Boolean(look.engine) })
  const id = useId()
  const data = options.data
  const knownModel = !look.model || data?.models.some((model) => model.name === look.model)
  const engine = useEngines().image.find((item) => item.id === look.engine)
  const declared = engine?.refine
  const times = (scale: number) => `${Math.round((canvas.width * scale) / 32) * 32}×${Math.round((canvas.height * scale) / 32) * 32}`
  return <div className="space-y-4">
    <FormField size="sm" label={role === 'pictures' ? 'Picture engine' : 'Edit engine'} htmlFor={`${id}-engine`}
      hint={role === 'pictures' ? 'Draws every scene\'s opening picture and the pictures Bit and you make in the bin, from words, references and a pose.' : 'Edits a picture by instruction (references allowed): fixes, a new angle, an extracted frame.'}>
      <Select id={`${id}-engine`} value={look.engine} onChange={(event) => onChange({ ...look, engine: event.target.value, model: null, loras: [], steps: null, refine: null, face: null, sampler: null, scheduler: null, cfg: null, negative: null })}>
        {engines.some((item) => item.id === look.engine) ? null : <option value={look.engine}>{look.engine} (not available)</option>}
        {engines.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
      </Select>
    </FormField>
    <FormField size="sm" label="Model" htmlFor={`${id}-model`}>
      <Select id={`${id}-model`} value={look.model ?? ''} disabled={!data} onChange={(event) => onChange({ ...look, model: event.target.value === '' ? null : event.target.value })}>
        <option value="">Default{data?.defaultModel ? ` (${data.models.find((model) => model.name === data.defaultModel)?.title || data.defaultModel})` : ''}</option>
        {knownModel ? null : <option value={look.model ?? ''}>{look.model} (not installed)</option>}
        {(data?.models ?? []).filter((model) => model.name !== '').map((model) => <option key={model.name} value={model.name}>{model.title || model.name}</option>)}
      </Select>
    </FormField>
    <FormField size="sm" label="LoRAs" hint="A LoRA follows its page's strength until you set one.">
      <LoraStackEditor value={look.loras} follow onChange={(loras) => onChange({ ...look, loras })} options={data} />
    </FormField>
    {role === 'pictures' ? <FormField size="sm" label="Picture size" htmlFor={`${id}-scale`} hint="The clip's shape at H3's size or a multiple of it; empty is the model's own size (Qwen-Image: 2× H3). LoRAs trained near 1 megapixel do best at H3's size.">
      <Select id={`${id}-scale`} value={String(look.scale ?? '')} onChange={(event) => onChange({ ...look, scale: event.target.value === '' ? null : Number(event.target.value) as 1 | 1.5 | 2 })}>
        <option value="">The model's own size</option>
        {SCALES.map((scale) => <option key={scale} value={scale}>{scale === 1 ? `H3's size (${times(1)})` : `${scale}× H3 (${times(scale)})`}</option>)}
      </Select>
    </FormField> : null}
    <FormField size="sm" label="Steps" hint="Empty: the model's own recipe.">{stepsInput(look.steps, (steps) => onChange({ ...look, steps }))}</FormField>
    <div className="grid gap-4 sm:grid-cols-2">
      <FormField size="sm" label="Sampler" htmlFor={`${id}-sampler`} hint={setupField('sampler').help}>
        <SamplerSelect id={`${id}-sampler`} kind="sampler" empty="From the recipe" value={look.sampler} onChange={(sampler) => onChange({ ...look, sampler })} />
      </FormField>
      <FormField size="sm" label="Scheduler" htmlFor={`${id}-scheduler`} hint={setupField('scheduler').help}>
        <SamplerSelect id={`${id}-scheduler`} kind="scheduler" empty="From the recipe" value={look.scheduler} onChange={(scheduler) => onChange({ ...look, scheduler })} />
      </FormField>
    </div>
    <FormField size="sm" label="CFG" hint={setupField('cfg').help}>
      <NumberBox ariaLabel="CFG" allowEmpty value={look.cfg ?? null} min={0} max={30} step={0.5} placeholder="From the recipe" className="h-9 w-28" onCommit={(cfg) => onChange({ ...look, cfg })} />
    </FormField>
    <FormField size="sm" label="Negative prompt" htmlFor={`${id}-negative`} hint={setupField('negative').help}>
      <Textarea id={`${id}-negative`} className="min-h-16 text-small" value={look.negative ?? ''} onChange={(event) => onChange({ ...look, negative: event.target.value })} />
    </FormField>
    {role === 'pictures' && declared ? <SecondPassField id={`${id}-pictures`} declared={declared} value={look.refine} modelName={look.model} engineId={look.engine} size={undefined} onChange={(refine) => onChange({ ...look, refine })} /> : null}
    {role === 'pictures' && engine?.face ? <FacePassField id={`${id}-pictures`} declared={engine.face} value={look.face} onChange={(face) => onChange({ ...look, face })} /> : null}
    {options.error ? <ErrorLine variant="banner" message={errorMessage(options.error)} /> : null}
  </div>
}

/** The Agent tab: the model Bit runs on (chosen in Settings), the tools he may use, and the system prompt override. */
function AgentTab({ sessionId, overrides, onChange }: { sessionId: string; overrides: ScratchSession['overrides']; onChange: (overrides: ScratchSession['overrides']) => void }) {
  const host = usePluginHost()
  const policies = usePolicies()
  const textId = useId()
  const model = useQuery(agentModelQuery(VIDEO_PROFILE, policies))
  const inspector = useQuery({ queryKey: ['agent-inspector', VIDEO_PROFILE, sessionId], queryFn: () => agentInspector({ data: { profileId: VIDEO_PROFILE, subjectId: sessionId } }) })
  const shipped = inspector.data?.systemPrompt.shipped ?? ''
  const text = overrides.systemPrompt ?? shipped
  const tools = (inspector.data?.tools ?? []).filter((tool) => !tool.agent)
  const groups = useMemo(() => {
    const by = new Map<string, typeof tools>()
    for (const tool of tools) by.set(tool.toolset, [...(by.get(tool.toolset) ?? []), tool])
    return [...by]
  }, [tools])
  const isOn = (name: string, locked: boolean) => locked || overrides.tools?.[name] !== false
  const toggle = (name: string, on: boolean) => {
    const next = { ...(overrides.tools ?? {}) }
    if (on) delete next[name]; else next[name] = false
    onChange({ ...overrides, tools: Object.keys(next).length ? next : undefined })
  }
  return <div className="space-y-4">
    <div className="rounded-md border border-border bg-muted/20 px-3 py-2 text-small">
      {model.data?.ok ? <p><span className="font-medium">{model.data.model}</span> <span className="text-muted-foreground">on {model.data.provider}</span></p>
        : model.data ? <p className="text-destructive">{model.data.error}</p> : <LoadingLine what="the model" />}
      <p className="mt-1 text-[11px] text-muted-foreground">The provider and model are chosen in Settings › Agents (for example xAI Grok, turned on under Settings › AI Providers); this session uses that choice.</p>
      <button type="button" onClick={() => void host.navigation.openSettings('agents')} className="mt-1 text-[11px] text-primary underline-offset-2 hover:underline">Open Settings › Agents</button>
    </div>
    <FormField size="sm" label="Tools" hint="A tool turned off is not offered to Bit in this session.">
      {groups.length ? groups.map(([toolset, list]) => <div key={toolset} className="space-y-1">
        <span className="block text-[10px] font-medium text-muted-foreground uppercase">{toolset}</span>
        <div className="grid gap-x-3 gap-y-0.5 sm:grid-cols-2">{list.map((tool) => <label key={tool.name} title={tool.description} className={cn('flex items-center gap-2 text-small', tool.locked && 'opacity-60')}>
          <input type="checkbox" checked={isOn(tool.name, tool.locked)} disabled={tool.locked} onChange={(event) => toggle(tool.name, event.target.checked)} />
          <span className="min-w-0 truncate font-mono text-[11px]">{tool.name}</span>
        </label>)}</div>
      </div>) : inspector.isError ? <p className="text-small text-muted-foreground">{errorMessage(inspector.error)}</p> : <LoadingLine what="the tools" className="text-small" />}
    </FormField>
    <FormField size="sm" label="System prompt" htmlFor={`${textId}`} hint={overrides.systemPrompt !== undefined ? 'This session overrides the shipped instructions.' : 'Using the shipped instructions. Edit to override them for this session only.'}>
      <Textarea id={textId} className="min-h-40 font-mono text-[11px]" value={text} disabled={!inspector.data}
        onChange={(event) => onChange({ ...overrides, systemPrompt: event.target.value === shipped ? undefined : event.target.value })} />
    </FormField>
    {overrides.systemPrompt !== undefined ? <Button size="sm" variant="outline" onClick={() => onChange({ ...overrides, systemPrompt: undefined })}>Use the shipped instructions</Button> : null}
  </div>
}

type Opening = 'picture' | 'words'
type Drafts = { video: ScratchVideo | null; pictures: ScratchLook | null; opening: Opening | null; overrides: ScratchSession['overrides'] | null }
const NO_DRAFTS: Drafts = { video: null, pictures: null, opening: null, overrides: null }

/** What a scene (row 1, a new-scene row) opens on when Bit renders it: a picture drawn with the setup below, or the words alone. */
function OpeningField({ value, onChange }: { value: Opening; onChange: (value: Opening) => void }) {
  const id = useId()
  return <FormField size="sm" label="Scenes open on" htmlFor={`${id}-opening`}
    hint={value === 'picture'
      ? 'Before Bit renders the first row of a scene, he draws its opening picture with this engine and model, and the video starts on it. Your own Render uses what the row holds.'
      : 'H3 starts each scene from its words alone; a picture you or Bit put on the row is still used.'}>
    <Select id={`${id}-opening`} value={value} onChange={(event) => onChange(event.target.value === 'words' ? 'words' : 'picture')}>
      <option value="picture">A picture drawn with these settings</option>
      <option value="words">The words alone</option>
    </Select>
  </FormField>
}

/**
 * Scratch's /config: Video (checkpoint, mode cards, H3 settings, LoRAs, canvas, steps), Pictures and Agent. It opens on the
 * session's saved values; Save writes one change per changed part, Cancel discards.
 */
export function ScratchConfigDialog({ sessionId, open, onOpenChange }: { sessionId: string; open: boolean; onOpenChange: (open: boolean) => void }) {
  const { session, write } = useScratchSession(sessionId)
  const engines = useEngines()
  const options = useQuery(scratchVideoOptionsQuery())
  const [tab, setTab] = useState<Tab>('video')
  const [drafts, setDrafts] = useState<Drafts>(NO_DRAFTS)
  const { run, busy: saving, error, clear } = useAction()
  useEffect(() => { if (!open) { setDrafts(NO_DRAFTS); clear(); setTab('video') } }, [open, clear])

  const imageEngines = engines.image.map((engine) => ({ id: engine.id, label: engine.label }))
  const video = drafts.video ?? session?.video ?? null
  const pictures = drafts.pictures ?? session?.pictures ?? null
  const opening: Opening = drafts.opening ?? (session?.opening === 'words' ? 'words' : 'picture')
  const overrides = drafts.overrides ?? session?.overrides ?? {}
  const dirty = Object.values(drafts).some((draft) => draft !== null)

  function save() {
    if (!session) return
    // the user's own change shows at once on the page, never staged for Bit
    markUserEdit()
    void run(async () => {
      if (drafts.video) {
        const next = drafts.video.aspect === 'custom' ? { ...drafts.video, size: h3FitSize(drafts.video.size) } : drafts.video
        const { seconds, ...video } = changedKeys(session.video, next)
        if (Object.keys(video).length) await write({ kind: 'video', video })
        // the length is the whole string's: every row runs it (the toolbar's change)
        if (seconds !== undefined) await write({ kind: 'length', seconds })
        // a bf16, fp16 or fp8 checkpoint that was chosen runs as its INT8 copy: picking it started the copy (its state line asks for
        // it); asked again here, so a copy that failed or was removed meanwhile starts over
        if (video.checkpoints) {
          const chosen = new Set([video.checkpoints.frames, video.checkpoints.references].filter((name): name is string => name !== null))
          for (const name of chosen) if (needsCopy(options.data?.checkpoints.find((item) => item.name === name))) void scratchCalls.prepareCheckpoint(name).catch(() => undefined)
        }
      }
      if (drafts.pictures) { const look = changedKeys(session.pictures, drafts.pictures); if (Object.keys(look).length) await write({ kind: 'pictures', look }) }
      if (drafts.opening && drafts.opening !== (session.opening === 'words' ? 'words' : 'picture')) await write({ kind: 'opening', opening: drafts.opening })
      if (drafts.overrides && !same(drafts.overrides, session.overrides)) await write({ kind: 'overrides', overrides: drafts.overrides })
      markUserEdit()
      onOpenChange(false)
    })
  }

  let body: ReactNode = <LoadingLine what="the session" className="text-small" />
  if (session && video && pictures) {
    body = tab === 'video'
      ? <VideoTab video={video} onChange={(change) => setDrafts((current) => ({ ...current, video: { ...(current.video ?? session.video), ...change } }))} />
      : tab === 'pictures'
        ? <div className="space-y-4">
          <OpeningField value={opening} onChange={(next) => setDrafts((current) => ({ ...current, opening: next }))} />
          <LookTab role="pictures" look={pictures} engines={imageEngines} canvas={video.size} onChange={(look) => setDrafts((current) => ({ ...current, pictures: look }))} />
        </div>
        : <AgentTab sessionId={sessionId} overrides={overrides} onChange={(next) => setDrafts((current) => ({ ...current, overrides: next }))} />
  }

  return <Modal open={open} onOpenChange={onOpenChange} width="lg" title="Scratch settings" description="How this session's videos and first-frame pictures are made, and how Bit works. Nothing changes until you save."
    bodyClassName="space-y-4 overflow-y-auto p-5"
    footer={<>
      <Button variant="outline" size="sm" onClick={() => onOpenChange(false)}>Cancel</Button>
      <Button size="sm" disabled={saving || !session || !dirty} onClick={save}>{saving ? 'Saving…' : 'Save'}</Button>
    </>}>
    <Tabs variant="segmented" ariaLabel="Scratch settings" value={tab} onChange={setTab} items={TABS} />
    {body}
    <ErrorLine variant="banner" message={error} onClear={clear} />
  </Modal>
}

/**
 * The opener for the page's own `/config` button: `const config = useScratchConfig(sessionId)`, then `config.open()` from the
 * button and `{config.dialog}` once in the tree.
 */
export function useScratchConfig(sessionId: string) {
  const [open, setOpen] = useState(false)
  // the dialog is in the tree only while it is open: closed, it follows nothing
  const show = useCallback(() => setOpen(true), [])
  const dialog = useMemo(() => sessionId && open ? <ScratchConfigDialog sessionId={sessionId} open onOpenChange={setOpen} /> : null, [sessionId, open])
  return { open: show, dialog }
}

const selectVideo = (view: ScratchView | null) => view?.session.video

/** The session's settings in one line: "Quality · 20 steps · 2 LoRAs" (it reads the video settings only). */
function useConfigSummary(sessionId: string) {
  const video = useScratchPart(sessionId, selectVideo)
  const modes = useQuery({ ...scratchModesQuery(null), enabled: Boolean(sessionId) })
  if (!video) return null
  const mode = modes.data?.find((item) => item.id === video.mode)
  const steps = video.steps ?? mode?.steps.frames ?? null
  const count = video.loras.length
  return [mode?.label ?? video.mode, steps !== null ? `${steps} steps` : null, count ? plural(count, 'LoRA') : null].filter(Boolean).join(' · ')
}

/** /config in Bit's dock (and `/config` anywhere the page offers it): the dialog on the open session, with the summary chip under the model. */
export const scratchConfigCommand: AgentPanelCommand = {
  name: 'config',
  description: 'Video and picture settings, and the agent, for this session',
  Dialog: ({ open, onOpenChange }) => {
    const sessionId = useCurrentScratchId()
    return sessionId ? <ScratchConfigDialog sessionId={sessionId} open={open} onOpenChange={onOpenChange} /> : null
  },
  Status: ({ onOpen }) => {
    const summary = useConfigSummary(useCurrentScratchId())
    return <button type="button" onClick={onOpen} className="flex w-full items-center gap-2 border-b border-border px-3 py-1.5 text-left text-small hover:bg-muted/50">
      <Settings2 className="size-3.5 shrink-0 text-muted-foreground" />
      <span className="min-w-0 flex-1 truncate text-muted-foreground">{summary ?? 'Reading the settings…'}</span>
      <span className="shrink-0 font-mono text-[10px] text-primary">/config</span>
    </button>
  },
}

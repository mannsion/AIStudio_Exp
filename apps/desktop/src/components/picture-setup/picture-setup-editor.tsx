import { RotateCcw } from 'lucide-react'
import '~/lib/image-inference/workflow-params'
import { createContext, Fragment, type ReactNode, useContext, useMemo } from 'react'
import { ClipSkipField } from '~/components/image-inference/clip-skip-field'
import { FacePassField } from '~/components/image-inference/face-pass-field'
import { LoraField } from '~/components/image-inference/lora-field'
import { ModelField } from '~/components/image-inference/model-field'
import { editingSummary, useImageCatalog, usePromptingDocs } from '~/components/image-inference/pieces'
import { SamplerSelect } from '~/components/image-inference/sampler-select'
import { SecondPassField } from '~/components/image-inference/second-pass-field'
import { SizeField } from '~/components/image-inference/size-field'
import { StepsField } from '~/components/image-inference/steps-field'
import { TextEncoderField } from '~/components/image-inference/text-encoder-field'
import { VaeField } from '~/components/image-inference/vae-field'
import { FormField } from '~/components/forms/field'
import { Button } from '~/components/ui/button'
import { Combobox } from '~/components/ui/combobox'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Segmented } from '~/components/ui/segmented'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import { Textarea } from '~/components/ui/textarea'
import { lineDefaultModel } from '~/lib/image-inference/lines'
import { pinnedLine } from '~/components/image-inference/model-field'
import { useEngines } from '~/lib/catalog/context'
import { hiddenChoices } from '~/lib/image-inference/catalog'
import type { ImageEditChoice, ImageModelChoice } from '~/lib/image-inference/config'
import { type ImagePrompting, presetFor } from '~/lib/image-inference/prompting'
import { useDraftText } from '~/lib/hooks/use-draft'
import { PRESETS, presetPerson, toH3Pose } from '~/lib/pose'
import {
  type CardUse, carryOver, engineFacts, fieldsFor, fromLabel, type LoraPolicy, type PictureSetup, type PictureSetupValues, resolveSetup, type SetupFieldGroup, type SetupSize,
  type SetupFieldId, type SetupLevel, type SetupLevelRef, type SetupParamDef, setupField, setupParamsFor, withSetupField, withSetupParam,
} from '~/lib/picture-setup'

/**
 * The one picture-setup editor: every field of a place's setup, grouped, each showing where its value
 * comes from. `levels` is the whole chain top first, `here` the level edited (its own part is `value`); what the level inherits
 * is what the chain resolves to without it, and each row shows "Set here" (with a reset to what it inherits) or "From <level>" /
 * "App default". A control sets the field at this level; an engine change starts every engine-bound field over here.
 */

/** The pinned engine line of a session: its engine is fixed, only its own models are offered. */
export type PictureSetupPinned = { engine: string; preset: string | null; title: string }

/**
 * A place's own size choices in place of the model's sizes (a film's look: the film's shape at the model's size). `empty` names
 * what no size means there; `drawn` is the size a run without one draws at (the second pass states what it makes of it).
 */
export type SetupSizeChoices = { empty: string; options: { size: SetupSize; label: string }[]; hint: string; drawn?: SetupSize | null }

export type PictureSetupEditorProps = {
  levels: readonly SetupLevel[]
  here: SetupLevelRef
  value: PictureSetup | null
  onChange: (next: PictureSetup | null) => void
  pinned?: PictureSetupPinned
  /** The groups shown (default all, in their order). */
  groups?: readonly SetupFieldGroup[]
  /** Fields not shown at all. */
  hide?: readonly SetupFieldId[]
  disabled?: boolean
  sizeChoices?: SetupSizeChoices
  /** What a field no level sets resolves to here (a place's own starting engine, as Scripts' jobs have); absent: the shared built-ins. */
  builtIn?: PictureSetupValues
}

const sizeKey = (size: SetupSize | null | undefined) => size ? `${size.width}x${size.height}` : ''

/** Closes the dialog around the editor, for links that leave it (Weightroom's pages); undefined outside one. */
export const SetupDismissContext = createContext<(() => void) | undefined>(undefined)

const GROUP_TITLES: readonly [SetupFieldGroup, string][] = [
  ['generate', 'Generate'], ['sampling', 'Sampling'], ['passes', 'Passes'], ['edit', 'Edits'], ['agent', 'Agent'], ['advanced', 'Advanced'],
]

const sameLevel = (a: Pick<SetupLevelRef, 'kind' | 'id'>, b: Pick<SetupLevelRef, 'kind' | 'id'>) => a.kind === b.kind && a.id === b.id

/** An id the page's elements and remembered keys can use: the level's kind and id in plain characters. */
const idFor = (ref: SetupLevelRef) => `setup-${ref.kind}-${ref.id}`.replace(/[^A-Za-z0-9_-]/g, '-')

export function PictureSetupEditor({ levels, here, value, onChange, pinned, groups, hide = [], disabled = false, sizeChoices, builtIn }: PictureSetupEditorProps) {
  const engines = useEngines()
  const prompting = usePromptingDocs()
  const dismiss = useContext(SetupDismissContext)
  const shownGroups = groups ?? GROUP_TITLES.map(([group]) => group)

  // the chain with this level's own part replaced by the value being edited: every field resolves from this
  const chain = useMemo<SetupLevel[]>(() => {
    const own: SetupLevel = { ref: here, set: value }
    return levels.some((level) => sameLevel(level.ref, here)) ? levels.map((level) => (sameLevel(level.ref, here) ? own : level)) : [...levels, own]
  }, [levels, here, value])
  const resolved = useMemo(() => resolveSetup(chain, builtIn), [chain, builtIn])
  const values = resolved.values
  const engineId = pinned?.engine ?? values.engine
  const engine = engines.imageEngine(engineId)
  const facts = engineFacts(engine)
  const base = idFor(here)

  const catalog = useImageCatalog(engineId).data
  // a model left at its default is the catalog's default model: its id is what the sizes and the second pass are read by
  const onLine = pinnedLine(pinned, prompting)
  const runsModel = values.model || (onLine && prompting ? lineDefaultModel(prompting, onLine, catalog) : null) || catalog?.defaultModel || null
  const model = runsModel ? catalog?.models.find((option) => option.name === runsModel) ?? null : null
  const hidden = new Set(hiddenChoices({ model: values.model, loras: values.loras, vae: values.vae, textEncoder: values.textEncoder }, catalog))
  const presets = prompting?.[engineId]?.presets ?? []
  const activePreset = presets.length ? presetFor(presets, model?.lineage ?? []) : null
  const paramDefs = setupParamsFor(engineId)

  const setField = <F extends SetupFieldId>(id: F, next: PictureSetupValues[F] | undefined) => onChange(withSetupField(value, id, next))
  const setParam = (name: string, next: PictureSetupValues['params'][string] | undefined) => onChange(withSetupParam(value, name, next))

  // an engine change: this level's engine-bound fields go (they belong to the engine they were chosen for)
  const pickEngine = (next: string) => {
    if (next !== values.engine) onChange({ ...(carryOver(value) ?? {}), engine: next })
  }
  // another model brings its own recipe: a step count this level set for the previous one no longer applies
  const pickModel = (name: string) => onChange(withSetupField(withSetupField(value, 'model', name), 'steps', undefined))
  const pickEdit = (next: string) => {
    if (next === (values.edit.use === 'engine' ? values.edit.engine : 'generation')) return
    setField('edit', next === 'generation' ? { use: 'generation' } : { use: 'engine', engine: next, model: '', loras: [], vae: '', textEncoder: '', clipSkip: null, steps: null })
  }

  const mark = (id: SetupFieldId) => <SetupMark from={resolved.from[id]} here={here} onReset={() => setField(id, undefined)} />

  /** A row with a plain control: its label, the control, its help line and where its value comes from. */
  const plainRow = (id: SetupFieldId, control: ReactNode) => <FormField size="sm" label={setupField(id).label} mark={mark(id)}>
    {control}
    <p className="text-small text-muted-foreground">{setupField(id).help}</p>
  </FormField>

  /** A row of fixed choices (a segmented control), with the help of the chosen one. */
  const choiceRow = (id: SetupFieldId, current: string, pick: (next: string) => void) => {
    const def = setupField(id)
    const picked = def.options?.find((option) => option.value === current)
    return <FormField size="sm" label={def.label} mark={mark(id)}>
      <Segmented label={def.label} value={current} options={[...(def.options ?? [])]} onChange={pick} />
      <p className="text-small text-muted-foreground">{def.help}</p>
      {picked?.help ? <p className="text-small text-muted-foreground">{picked.help}</p> : null}
    </FormField>
  }

  /** One workflow parameter: a number, text, a switch or a choice, its own inheritance. */
  const paramRow = (def: SetupParamDef) => {
    const current = values.params[def.name] ?? def.default
    const reset = () => onChange(withSetupParam(value, def.name, undefined))
    const control = def.kind === 'number'
      ? <NumberBox ariaLabel={def.label} value={typeof current === 'number' ? current : null} min={def.min} max={def.max} step={def.step} integer={Number.isInteger(def.step ?? 1)} className="h-7 w-28"
          onCommit={(next) => setParam(def.name, next)} />
      : def.kind === 'toggle'
        ? <Switch checked={current === true} onCheckedChange={(next) => setParam(def.name, next)} aria-label={def.label} />
        : def.kind === 'choice'
          ? <Segmented label={def.label} value={String(current)} options={[...(def.options ?? [])]} onChange={(next) => setParam(def.name, next)} />
          : def.name === 'krea_pose_json'
            ? <div className="space-y-2"><Select aria-label="Load pose preset" value="" onChange={(event) => {
                if (!event.target.value) return
                const width = values.size?.width ?? 1024, height = values.size?.height ?? 1024
                setParam(def.name, JSON.stringify(toH3Pose({ people: [presetPerson(event.target.value, { aspect: width / height })] }, width, height)))
              }}><option value="">Load a pose preset…</option>{PRESETS.map((preset) => <option key={preset.id} value={preset.id}>{preset.label}</option>)}</Select>
              <DraftText id={`${base}-param-${def.name}`} label={def.label} stored={typeof current === 'string' ? current : ''} multiline onCommit={(text) => setParam(def.name, text)} /></div>
            : <DraftText id={`${base}-param-${def.name}`} label={def.label} stored={typeof current === 'string' ? current : ''} onCommit={(text) => setParam(def.name, text)} />
    return <FormField key={def.name} size="sm" label={def.label} mark={<SetupMark from={resolved.paramsFrom[def.name] ?? null} here={here} onReset={reset} />}>
      {control}
      <p className="text-small text-muted-foreground">{def.help}</p>
    </FormField>
  }

  /** The edit row: the same as generation, or another engine with a model and LoRAs of its own. */
  const editRow = () => {
    const editing = values.edit.use === 'engine' ? values.edit : null
    const editEngine = editing ? engines.imageEngine(editing.engine) : engine
    return <FormField size="sm" label={setupField('edit').label} mark={mark('edit')}>
      <Combobox id={`${base}-edit-engine`} aria-label="Edit with" value={editing ? editing.engine : 'generation'} placeholder="Same as generation"
        options={[{ value: 'generation', label: 'Same as generation' }, ...engines.image.map((item) => ({ value: item.id, label: item.label }))]}
        searchPlaceholder="Filter engines" emptyText="No engine matches" onChange={(next) => { if (next) pickEdit(next) }} />
      <p className="text-small text-muted-foreground">
        {editing
          ? `${editEngine.label}: ${editingSummary(editEngine)}. Every image is edited this way, whatever made it.`
          : `${engine.label} with the model and LoRA above: ${editingSummary(engine)}.`}
      </p>
      {editing ? <EditEngineChoice base={base} engineId={editing.engine} value={editing} prompting={prompting} onChange={(patch) => setField('edit', { ...editing, ...patch })} /> : null}
    </FormField>
  }

  /** One row of the editor, by field. */
  function fieldRow(id: SetupFieldId): ReactNode {
    switch (id) {
      case 'engine': return plainRow(id, pinned
        ? <p className="text-ui text-foreground">{pinned.title} · pinned: another engine line is another session</p>
        : <Combobox id={`${base}-engine`} aria-label="Engine" value={engineId} placeholder="Engine"
            options={engines.image.map((item) => ({ value: item.id, label: item.label }))}
            searchPlaceholder="Filter engines" emptyText="No engine matches" onChange={(next) => { if (next) pickEngine(next) }} />)
      case 'preset': return plainRow(id, pinned
        ? <p className="text-ui text-foreground">{presets.find((item) => item.id === pinned.preset)?.label ?? presets[0]?.label ?? engine.label}</p>
        : <Combobox id={`${base}-preset`} aria-label="Preset" value={values.preset ?? ''} placeholder="The engine's own"
            options={[{ value: '', label: 'The engine\'s own' }, ...presets.map((item) => ({ value: item.id, label: item.label }))]}
            searchPlaceholder="Filter presets" emptyText="No preset matches" onChange={(next) => setField('preset', next || null)} />)
      case 'model': return <ModelField id={base} engineId={engineId} prompting={prompting} line={pinned} value={values.model} hidden={hidden}
        mark={mark('model')} onChange={pickModel} onClose={dismiss} />
      case 'loras': return <LoraField id={base} engineId={engineId} model={model} value={values.loras} hidden={hidden} mark={mark('loras')}
        onChange={(next) => setField('loras', next)} onClose={dismiss} />
      case 'vae': return <VaeField id={base} engineId={engineId} value={values.vae} hidden={hidden} canDownload={(catalog?.models.length ?? 0) > 0} mark={mark('vae')}
        onChange={(next) => setField('vae', next)} />
      case 'textEncoder': return facts.textEncoder
        ? <TextEncoderField id={base} engineId={engineId} value={values.textEncoder} hidden={hidden} mark={mark('textEncoder')} onChange={(next) => setField('textEncoder', next)} />
        : null
      case 'steps': return <StepsField id={base} engineId={engineId} prompting={prompting} model={model} loras={values.loras} role="generate" value={values.steps}
        mark={mark('steps')} onChange={(next) => setField('steps', next)} />
      case 'clipSkip': return facts.clipSkip
        ? <ClipSkipField value={values.clipSkip} preset={activePreset} mark={mark('clipSkip')} onChange={(next) => setField('clipSkip', next)} />
        : null
      case 'size': return sizeChoices
        ? <FormField size="sm" label={setupField('size').label} mark={mark('size')}>
            <Select aria-label={setupField('size').label} value={sizeKey(values.size)}
              onChange={(event) => { const [width, height] = event.target.value.split('x').map(Number); setField('size', event.target.value ? { width: width!, height: height! } : undefined) }}>
              <option value="">{sizeChoices.empty}</option>
              {values.size && !sizeChoices.options.some((option) => sizeKey(option.size) === sizeKey(values.size)) ? <option value={sizeKey(values.size)}>{values.size.width}×{values.size.height}</option> : null}
              {sizeChoices.options.map((option) => <option key={sizeKey(option.size)} value={sizeKey(option.size)}>{option.size.width}×{option.size.height} ({option.label})</option>)}
            </Select>
            <p className="text-small text-muted-foreground">{sizeChoices.hint}</p>
          </FormField>
        : <SizeField modelId={model?.id} engineId={engineId} value={values.size} mark={mark('size')} onChange={(next) => setField('size', next)} />
      case 'refine': {
        const declared = engine.refine
        return declared
          ? <SecondPassField key={`refine:${model?.id ?? 'none'}`} id={base} declared={declared} value={values.refine} modelId={model?.id} modelName={values.model} engineId={engineId}
              size={values.size ?? sizeChoices?.drawn ?? null} mark={mark('refine')} onChange={(next) => setField('refine', next)} />
          : null
      }
      case 'face': {
        const declared = engine.face
        return declared
          ? <FacePassField id={base} declared={declared} value={values.face} mark={mark('face')} onChange={(next) => setField('face', next)} />
          : null
      }
      case 'edit': return editRow()
      case 'modelCard': return choiceRow(id, values.modelCard, (next) => setField('modelCard', next as CardUse))
      case 'loraCards': return choiceRow(id, values.loraCards, (next) => setField('loraCards', next as CardUse))
      case 'loraPolicy': return choiceRow(id, values.loraPolicy, (next) => setField('loraPolicy', next as LoraPolicy))
      case 'cardPrompting': return plainRow(id, <DraftText id={`${base}-card`} label={setupField(id).label} stored={values.cardPrompting} multiline
        onCommit={(text) => setField('cardPrompting', text)} />)
      case 'sampler': case 'scheduler':
        return plainRow(id, <SamplerSelect kind={id} empty="From the recipe" value={values[id] ? String(values[id]) : null} onChange={(next) => setField(id, (next ?? undefined) as never)} />)
      case 'cfg': return plainRow(id, <NumberBox ariaLabel={setupField(id).label} allowEmpty value={typeof values.cfg === 'number' ? values.cfg : null} min={0} max={30} step={0.5}
        placeholder="From the recipe" className="h-7 w-28" onCommit={(next) => setField(id, (next ?? undefined) as never)} />)
      case 'negative': return plainRow(id, <DraftText id={`${base}-negative`} label={setupField(id).label} stored={String(values.negative ?? '')} multiline
        onCommit={(text) => setField(id, (text || undefined) as never)} />)
      case 'params': return paramDefs.map((def) => paramRow(def))
      default: return null
    }
  }

  return <fieldset disabled={disabled} className="min-w-0 space-y-6 disabled:opacity-60">
    {GROUP_TITLES.filter(([group]) => shownGroups.includes(group)).map(([group, title]) => {
      const defs = fieldsFor(facts).filter((def) => def.group === group && !hide.includes(def.id) && (def.id !== 'params' || paramDefs.length > 0))
      if (!defs.length) return null
      return <section key={group} className="space-y-4">
        <h3 className="text-[10px] font-semibold tracking-wider text-muted-foreground uppercase">{title}</h3>
        {defs.map((def) => <Fragment key={def.id}>{fieldRow(def.id)}</Fragment>)}
      </section>
    })}
  </fieldset>
}

/** Where a row's value comes from: "Set here" with a reset to what it inherits, else "From <level>" or "App default". */
function SetupMark({ from, here, onReset }: { from: SetupLevelRef | null; here: SetupLevelRef; onReset: () => void }) {
  if (from && sameLevel(from, here)) return <span className="flex shrink-0 items-center gap-1">
    <span className="rounded-full bg-primary/15 px-2 py-0.5 text-[11px] font-medium text-primary">Set here</span>
    <Button type="button" variant="ghost" size="icon-sm" aria-label="Reset to what it inherits" onClick={onReset}><RotateCcw className="size-3.5" /></Button>
  </span>
  return <span className="min-w-0 truncate text-small text-muted-foreground">{fromLabel(from, here)}</span>
}

/** A text kept as a draft while it is typed and saved when the field loses focus (a prompt's words, a text parameter). */
function DraftText({ id, label, stored, multiline = false, onCommit }: { id: string; label: string; stored: string; multiline?: boolean; onCommit: (text: string) => void }) {
  const draft = useDraftText(stored, onCommit, { delayMs: null })
  return multiline
    ? <Textarea id={id} aria-label={label} rows={3} value={draft.value} onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur} />
    : <Input id={id} aria-label={label} value={draft.value} onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur} />
}

/** The model, LoRAs, VAE, text encoder, clip skip and steps of an edit engine of the picture's own (its edit choice, not the generation's). */
function EditEngineChoice({ base, engineId, value, prompting, onChange }: {
  base: string; engineId: string; value: Extract<ImageEditChoice, { use: 'engine' }>
  prompting: ImagePrompting | undefined
  onChange: (patch: Partial<ImageModelChoice>) => void
}) {
  const engine = useEngines().imageEngine(engineId)
  const catalog = useImageCatalog(engineId).data
  const model = catalog?.models.find((option) => option.name === (value.model || catalog.defaultModel)) ?? null
  const hidden = new Set(hiddenChoices(value, catalog))
  const presets = prompting?.[engineId]?.presets ?? []
  const preset = presets.length ? presetFor(presets, model?.lineage ?? []) : null
  const id = `${base}-edit-${engineId}`
  return <div className="space-y-4">
    <ModelField id={id} engineId={engineId} prompting={prompting} value={value.model} hidden={hidden}
      onChange={(name) => onChange({ model: name, steps: name === value.model ? value.steps : null })} />
    <LoraField id={id} engineId={engineId} model={model} value={value.loras} hidden={hidden} onChange={(loras) => onChange({ loras })} />
    {engine.vae ? <VaeField id={id} engineId={engineId} value={value.vae} hidden={hidden} canDownload={(catalog?.models.length ?? 0) > 0} onChange={(vae) => onChange({ vae })} /> : null}
    {engine.textEncoder ? <TextEncoderField id={id} engineId={engineId} value={value.textEncoder} hidden={hidden} onChange={(textEncoder) => onChange({ textEncoder })} /> : null}
    {engine.clipSkip ? <ClipSkipField value={value.clipSkip} preset={preset} onChange={(clipSkip) => onChange({ clipSkip })} /> : null}
    <StepsField id={id} engineId={engineId} prompting={prompting} model={model} loras={value.loras} role="edit" value={value.steps} onChange={(steps) => onChange({ steps })} />
  </div>
}

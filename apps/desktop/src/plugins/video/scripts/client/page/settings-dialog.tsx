import { useQuery } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { H3SamplingFields, stepsInput } from '~/components/h3-settings'
import { LoraStackEditor } from '~/components/h3-settings/lora-stack-editor'
import { SizePicker } from '~/components/image-inference/size-picker'
import { PictureSetupEditor } from '~/components/picture-setup'
import { Button } from '~/components/ui/button'
import { LoadingLine } from '~/components/ui/empty-state'
import { Modal } from '~/components/ui/modal'
import { Segmented } from '~/components/ui/segmented'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import { Tabs } from '~/components/ui/tabs'
import { NsfwSwitch } from '~/components/workspaces/nsfw-switch'
import { parseSizeText, sizeText } from '~/lib/image-inference/size-text'
import { type PictureSetup, type SetupFieldGroup, fromLabel } from '~/lib/picture-setup'
import { useWorkspacePictureLevels } from '~/lib/picture-setup/use-workspace'
import { H3_MULTIPLE } from '~/lib/video/h3'
import { CANVAS_HINT, CANVAS_OPTIONS } from '../kit/canvas-options'
import type { Entity, EntityKind, LoraChoice, PictureJob, ScriptFlow, ScriptsSession, ScriptsSettings } from '../../contracts/types'
import { adultOf, editEngineOf, flowOf } from '../../domain/defaults'
import { isStatedAdult } from '../../domain/derive'
import { builtInFor, entitySetups, JOB_HELP, JOB_LABEL, jobLevels, jobSetups, levelRef, PICTURE_JOBS, resolveJob } from '../../domain/pictures'
import { getScriptsVideoOptions } from '../api'
import { MEDIUM_HELP, MediumField } from '../kit/medium-field'
import { LoraList, useLoraPickers } from '../focus/shot-loras'
import { useRemembered, useScripts } from '../state/hooks'

/**
 * The script's /config: every picture the script makes is resolved from one chain of the shared picture-setup
 * levels, top first: the workspace's picture defaults, the script's own setup for the job, then the one character, outfit, object or
 * place's own (domain/pictures.ts). This dialog edits one level of one job at a time through the shared editor, each field marked
 * with where its value comes from; a field left alone inherits. Bit never chooses any of it. Changes apply as they are made.
 */

type Tab = 'pictures' | 'video' | 'script'
const TABS: { id: Tab; label: string }[] = [{ id: 'pictures', label: 'Pictures' }, { id: 'video', label: 'Video' }, { id: 'script', label: 'Script' }]
/** The groups of the shared editor a job shows: what generates, its sampling and its passes. Edits are a job of their own, and the agent never picks. */
const GROUPS: readonly SetupFieldGroup[] = ['generate', 'sampling', 'passes']
const KIND_LABEL: Record<string, string> = { character: 'Characters', outfit: 'Outfits', object: 'Objects', place: 'Places' }
const SCRIPT_SCOPE = 'script'

const NO_VIDEO: NonNullable<ScriptsSettings['video']> = { frames: null, references: null, loras: [] }
/** The script's switches the drive reads: adult content (under the workspace's NSFW setting) and whether pictures and takes are checked. */
type Switches = { adult?: boolean; checks?: boolean }
type Settings = ScriptsSettings & Switches

/** One switch on a row: its label and what it does now, the switch at the right. */
function SwitchRow({ id, label, hint, checked, disabled, onChange }: { id: string; label: string; hint: string; checked: boolean; disabled?: boolean; onChange: (next: boolean) => void }) {
  return <div className="flex items-start justify-between gap-3">
    <div className="min-w-0">
      <label htmlFor={id} className="text-ui font-medium">{label}</label>
      <p className="text-small text-muted-foreground">{hint}</p>
    </div>
    <Switch id={id} checked={checked} disabled={disabled} onCheckedChange={onChange} className="mt-0.5 border-border data-[state=unchecked]:bg-input" />
  </div>
}

/** The script's own adult content switch, at the top of Settings: off by default, and only possible while the workspace allows NSFW. */
function AdultSwitch({ session, workspace }: { session: ScriptsSession; workspace: boolean }) {
  const { actions } = useScripts()
  const on = adultOf(session, workspace)
  const hint = !workspace
    ? 'Off: this workspace’s NSFW setting is off (Script tab, or the workspace menu), so nothing in any script is drawn bare and no adult model or LoRA is used.'
    : on
      ? 'On: characters with a stated age of 18 or over are drawn bare on the Bare references job, and the adult LoRAs (Script tab) go on every picture and take showing them bare. Anyone without a stated adult age is drawn clothed with no LoRAs.'
      : 'Off for this script: characters are drawn in plain underwear (clothed without a stated adult age) and no adult LoRA is used.'
  const set = (next: boolean) => { const patch: Partial<Settings> = { adult: next }; void actions.change({ type: 'settings', patch: patch as Partial<ScriptsSettings> }) }
  return <div className="rounded-md border border-border p-3">
    <SwitchRow id="scripts-adult" label="Adult content" hint={hint} checked={on} disabled={!workspace}
      onChange={set} />
  </div>
}

/** One job of one level (the script's, or an entity's) through the shared editor; the workspace's defaults sit under it. */
function JobSetup({ session, job, entity, adult }: { session: ScriptsSession; job: PictureJob; entity: Entity | null; adult: boolean }) {
  const { actions } = useScripts()
  // the workspace's defaults are per engine: the engine the script's and the entity's levels pick for this job
  const engine = resolveJob(session, [], job, entity).values.engine
  const workspace = useWorkspacePictureLevels(engine)
  const levels = jobLevels(session, workspace, job, entity)
  const here = levelRef(session, job, entity)
  const own = (entity ? entitySetups(entity) : jobSetups(session))[job] ?? null
  const save = (next: PictureSetup | null) => {
    void actions.change(entity ? { type: 'entity.update', id: entity.id, patch: { pictures: { [job]: next } } } : { type: 'settings', patch: { pictures: { [job]: next } } })
  }
  const { from } = resolveJob(session, workspace, job, entity)
  return <div className="space-y-3">
    <div className="flex items-start justify-between gap-3">
      <p className="text-small text-muted-foreground">{JOB_HELP[job]}{job === 'bare' && !adult ? ' Adult content is off for this script, so nothing is drawn bare.' : ''}</p>
      {own ? <Button variant="ghost" size="sm" className="shrink-0" onClick={() => save(null)}>{entity ? 'Use the script’s' : 'Use the defaults'}</Button> : null}
    </div>
    <p className="text-[11px] text-muted-foreground">Engine: {fromLabel(from.engine, here)} · Model: {fromLabel(from.model, here)} · LoRAs: {fromLabel(from.loras, here)}</p>
    <PictureSetupEditor key={`${here.id}`} levels={levels} here={here} value={own} onChange={save} groups={GROUPS} builtIn={builtInFor(session.settings, job)} />
  </div>
}

/** The Pictures tab: the scope (the script, or one entity), the job, and that level's setup for it. */
function PicturesTab({ session, adult }: { session: ScriptsSession; adult: boolean }) {
  const [scope, setScope] = useRemembered<string>('settings-scope', SCRIPT_SCOPE)
  const [job, setJob] = useRemembered<PictureJob>('settings-job', 'draw')
  const entity = session.entities.find((one) => one.id === scope) ?? null
  const kinds = useMemo(() => {
    const groups = new Map<EntityKind, Entity[]>()
    for (const one of session.entities) groups.set(one.kind, [...groups.get(one.kind) ?? [], one])
    return [...groups.entries()]
  }, [session.entities])
  // bare references belong to the script and its characters
  const jobs = PICTURE_JOBS.filter((one) => one !== 'bare' || !entity || entity.kind === 'character')
  const shownJob = jobs.includes(job) ? job : 'draw'
  const ownJobs = entity ? PICTURE_JOBS.filter((one) => entitySetups(entity)[one]) : []
  return <div className="space-y-4">
    <FormField size="sm" label="Setup for" htmlFor="scripts-scope" hint="The script’s setup is under every character, outfit, object and place; one of them sets only what it changes.">
      <Select id="scripts-scope" value={entity ? entity.id : SCRIPT_SCOPE} onChange={(event) => setScope(event.target.value)}>
        <option value={SCRIPT_SCOPE}>The script</option>
        {kinds.map(([kind, list]) => <optgroup key={kind} label={KIND_LABEL[kind] ?? kind}>
          {list.map((one) => <option key={one.id} value={one.id}>{one.name}{PICTURE_JOBS.some((aJob) => entitySetups(one)[aJob]) ? ' · own' : ''}</option>)}
        </optgroup>)}
      </Select>
    </FormField>
    <Segmented label="Job" value={shownJob} options={jobs.map((one) => ({ value: one, label: `${JOB_LABEL[one]}${ownJobs.includes(one) ? ' ·' : ''}` }))} onChange={setJob} />
    <JobSetup key={`${scope}:${shownJob}`} session={session} job={shownJob} entity={entity} adult={adult} />
  </div>
}

/** The video engine's own choices: the take preset, a checkpoint for each H3 task (empty: the preset's), the take sampling over the preset's and LoRAs after the preset's. */
function VideoTab({ session, adult }: { session: ScriptsSession; adult: boolean }) {
  const { view, actions } = useScripts()
  const settings = session.settings
  const apply = (patch: Partial<ScriptsSettings>) => { void actions.change({ type: 'settings', patch }) }
  const presets = view?.presets ?? []
  const options = useQuery({ queryKey: ['video-scripts-video-options'], queryFn: () => getScriptsVideoOptions(), staleTime: 60_000 }).data
  const video = settings.video ?? NO_VIDEO
  const put = (patch: Partial<typeof video>) => apply({ video: { ...video, ...patch } })
  const sound = video.sound ?? { pass: 'auto' as const, steps: 8, denoise: 0.7 }
  const putSound = (next: typeof sound) => put({ sound: next })
  const checkpoint = (task: 'frames' | 'references', label: string) => <FormField size="sm" label={label} htmlFor={`scripts-video-${task}`} hint="Empty: the take preset’s checkpoint. Any H3 checkpoint runs with any preset as you set it; a bf16, fp16 or fp8 file runs as its INT8 copy.">
    <Select id={`scripts-video-${task}`} value={video[task] ?? ''} onChange={(event) => put({ [task]: event.target.value || null })}>
      <option value="">The preset’s</option>
      {(options?.checkpoints ?? []).map((one) => <option key={one.name} value={one.name}>{one.title || one.name}</option>)}
      {video[task] && !options?.checkpoints.some((one) => one.name === video[task]) ? <option value={video[task]!}>{video[task]} (not installed)</option> : null}
    </Select>
  </FormField>
  return <div className="space-y-4">
    <FormField size="sm" label="Take preset" htmlFor="scripts-preset" hint="The MiniMax H3 preset takes render at.">
      <Select id="scripts-preset" value={settings.preset} onChange={(event) => apply({ preset: event.target.value })}>
        {presets.some((preset) => preset.id === settings.preset) ? null : <option value={settings.preset}>{settings.preset} (not available)</option>}
        {presets.map((preset) => <option key={preset.id} value={preset.id}>{preset.label}</option>)}
      </Select>
    </FormField>
    {checkpoint('references', 'Video model (references)')}
    {checkpoint('frames', 'Video model (frames)')}
    <FormField size="sm" label="Steps" htmlFor="scripts-video-steps" hint="Empty: the preset’s (a speed LoRA sets its own). Steps, sampler, scheduler and shifts set here are kept as set.">
      {stepsInput(video.steps ?? null, (steps) => put({ steps: steps === null ? null : Math.min(100, steps) }), 'Preset’s', 'scripts-video-steps')}
    </FormField>
    <H3SamplingFields value={{ sampler: video.sampler ?? null, scheduler: video.scheduler ?? null, shift: video.shift ?? null }} source="preset’s" onChange={put} />
    <div className="grid gap-4 sm:grid-cols-3">
      <FormField size="sm" label="Attention" htmlFor="scripts-video-attention" hint="Fast INT8 (Comfy Kitchen) is about twice as fast. Runs as you set it, on any model.">
        <Select id="scripts-video-attention" value={video.attention ?? ''} onChange={(event) => put({ attention: event.target.value === '' ? null : event.target.value as 'kitchen' | 'pytorch' })}>
          <option value="">The preset’s</option>
          <option value="kitchen">Fast INT8 (Comfy Kitchen)</option>
          <option value="pytorch">Exact (PyTorch)</option>
        </Select>
      </FormField>
      <FormField size="sm" label="Sparse attention" htmlFor="scripts-video-sparse" hint="Skips attention blocks after the first fifth of the steps: faster on long shots.">
        <Select id="scripts-video-sparse" value={video.sparse === false ? 'off' : video.sparse ? video.sparse.method : ''}
          onChange={(event) => { const key = event.target.value; put({ sparse: key === '' ? null : key === 'off' ? false : { method: key as 'sol-attn' | 'vsa' | 'sla', value: key === 'sol-attn' ? 1.3 : 10, start: 0.2, end: 1 } }) }}>
          <option value="">The preset’s</option>
          <option value="off">Off (dense)</option>
          <option value="sol-attn">Sol-Attn</option>
          <option value="sla">SLA</option>
          <option value="vsa">VSA (FastH3 weights)</option>
        </Select>
      </FormField>
      <FormField size="sm" label="Reference detail" htmlFor="scripts-video-detail" hint="Max: sharper identity from reference pictures, slower.">
        <Select id="scripts-video-detail" value={video.refDetail ?? ''} onChange={(event) => put({ refDetail: event.target.value === '' ? null : event.target.value as 'match' | 'max' })}>
          <option value="">The preset’s</option>
          <option value="match">Match</option>
          <option value="max">Max</option>
        </Select>
      </FormField>
    </div>
    {video.sparse ? <div className="grid gap-4 sm:grid-cols-3">
      <FormField size="sm" label="Sparsity" hint="Sol-Attn: tau 0–4; SLA and VSA: keep percent.">
        <NumberBox ariaLabel="Sparse value" value={video.sparse.value} min={0} max={100} step={0.1} className="w-28" onCommit={(value) => video.sparse && put({ sparse: { ...video.sparse, value } })} />
      </FormField>
      <FormField size="sm" label="From" hint="Share of the steps before it starts.">
        <NumberBox ariaLabel="Sparse start" value={video.sparse.start} min={0} max={1} step={0.05} className="w-28" onCommit={(start) => video.sparse && put({ sparse: { ...video.sparse, start } })} />
      </FormField>
      <FormField size="sm" label="Until" hint="Share of the steps it stops at.">
        <NumberBox ariaLabel="Sparse end" value={video.sparse.end} min={0} max={1} step={0.05} className="w-28" onCommit={(end) => video.sparse && put({ sparse: { ...video.sparse, end } })} />
      </FormField>
    </div> : null}
    <FormField size="sm" label="Video LoRAs" hint="Applied after the preset’s own LoRAs on every take.">
      <LoraStackEditor follow value={video.loras} onChange={(next) => put({ loras: next.map(({ name, strength }) => ({ name, strength })) })} options={options} />
    </FormField>
    <div className="grid gap-4 sm:grid-cols-3">
      <FormField size="sm" label="Sound pass" htmlFor="scripts-video-sound" hint="Turbo and concept LoRAs wreck the sound (hum). The pass freezes the picture and re-draws only the sound on the base model without LoRAs. Auto: when the take used a LoRA beyond the mode's own.">
        <Select id="scripts-video-sound" value={sound.pass} onChange={(event) => putSound({ ...sound, pass: event.target.value as 'auto' | 'on' | 'off' })}>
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
    {adult ? <p className="text-small text-muted-foreground">Adult take LoRAs are under Script.</p> : null}
  </div>
}

/** The Script tab: how shots are made and checked, the canvas, the workspace's NSFW setting and the adult LoRAs. */
function ScriptTab({ session, adult, workspace }: { session: ScriptsSession; adult: boolean; workspace: boolean }) {
  const { actions } = useScripts()
  const settings = session.settings as Settings
  const apply = (patch: Partial<Settings>) => { void actions.change({ type: 'settings', patch: patch as Partial<ScriptsSettings> }) }
  const { picture, video } = useLoraPickers(editEngineOf(session))
  const loras = settings.adultLoras ?? { picture: [], video: [] }
  const characters = session.entities.filter((one) => one.kind === 'character')
  const onCharacter = (id: string, next: LoraChoice[]) => { void actions.change({ type: 'entity.update', id, patch: { adultLoras: next } }) }
  return <div className="space-y-4">
    <FormField size="sm" label="Medium" htmlFor="scripts-medium" hint={MEDIUM_HELP}>
      <MediumField id="scripts-medium" />
    </FormField>
    <div className="space-y-3 rounded-md border border-border p-3">
      <SwitchRow id="scripts-flow" label="Continuous" checked={flowOf(session) === 'continuous'} onChange={(next) => apply({ flow: (next ? 'continuous' : 'shots') satisfies ScriptFlow })}
        hint={flowOf(session) === 'continuous' ? 'On: each shot after a scene’s first carries on from the take before (its last frames, sound and references), rendered in story order.' : 'Off: every shot starts from its own scene drawing, with cuts between.'} />
      <SwitchRow id="scripts-checks" label="Check pictures and takes" checked={settings.checks === true} onChange={(next) => apply({ checks: next })}
        hint={settings.checks === true ? 'On: the drive checks every scene drawing and take before it goes on.' : 'Off: the drive goes on without checking pictures and takes.'} />
    </div>
    <FormField size="sm" label="Canvas" hint={CANVAS_HINT}>
      <SizePicker ariaLabel="Canvas" value={sizeText(settings.canvas)} options={CANVAS_OPTIONS} allowCustom multiple={H3_MULTIPLE} min={256} current={settings.canvas}
        onChange={(text) => { const parsed = text ? parseSizeText(text) : null; if (parsed?.kind === 'size') apply({ canvas: { width: parsed.width, height: parsed.height } }) }} />
    </FormField>
    <div className="space-y-3 rounded-md border border-border p-3">
      <FormField size="sm" label="NSFW (this workspace)" htmlFor="scripts-nsfw"
        hint={workspace ? 'On: adult models and LoRAs are listed, and a script set to Adult content (above the tabs) may use them. Off: they are hidden and never used anywhere in the workspace.' : 'Off: adult models and LoRAs are hidden and never used, and no script can turn adult content on.'}>
        <NsfwSwitch id="scripts-nsfw" />
      </FormField>
      {adult
        ? <div className="space-y-3">
          <LoraList label="Adult picture LoRAs for everyone (bare references, their views and scene drawings)" value={loras.picture} known={picture.known} options={picture.options} readOnly={false}
            onChange={(next) => apply({ adultLoras: { ...loras, picture: next } })} />
          <LoraList label="Adult take LoRAs (takes showing someone bare)" value={loras.video} known={video.known} options={video.options} readOnly={false}
            onChange={(next) => apply({ adultLoras: { ...loras, video: next } })} />
          {characters.map((one) => isStatedAdult(one)
            ? <LoraList key={one.id} label={`${one.name}’s body LoRAs (pictures of ${one.name} bare)`} value={one.adultLoras ?? []} known={picture.known} options={picture.options} readOnly={false}
                onChange={(next) => onCharacter(one.id, next)} />
            : <p key={one.id} className="text-small text-muted-foreground">{one.name} has no stated age of 18 or over, so is always drawn clothed with no LoRAs.</p>)}
          <p className="text-small text-muted-foreground">Used only where a stated adult is seen bare, each picture with the LoRAs of who is bare in it; their trigger words go first. The picture LoRAs are the editing job’s engine’s, so they run on every picture job on that engine. A woman’s or a man’s body LoRA goes on that character.</p>
        </div>
        : <p className="text-small text-muted-foreground">The adult LoRAs show here while Adult content is on.</p>}
    </div>
  </div>
}

/**
 * Settings of the script: its pictures (one setup per job, the script's under every entity's own), its video (preset, checkpoints,
 * LoRAs) and the script itself (shots, canvas, adult content). Every control applies as it is changed; there is nothing to save.
 * `entity` opens the Pictures tab on that entity's own setups.
 */
export function SettingsDialog({ open, onOpenChange, entity }: { open: boolean; onOpenChange: (open: boolean) => void; entity?: string }) {
  const { session, view } = useScripts()
  const [tab, setTab] = useState<Tab>('pictures')
  const [, setScope] = useRemembered<string>('settings-scope', SCRIPT_SCOPE)
  // the workspace's NSFW setting is the ceiling; the script's own switch turns adult content on under it
  const workspace = view?.adultContent === true
  const adult = session ? adultOf(session, workspace) : false
  return <Modal open={open} onOpenChange={(next) => { if (next && entity) { setScope(entity); setTab('pictures') } onOpenChange(next) }} width="xl" height="44rem" title="Settings"
    description="What this script’s pictures and takes are made with. A field left alone inherits from the level above; changes apply as you make them."
    bodyClassName="flex flex-col gap-3 overflow-hidden"
    footer={<Button variant="outline" size="sm" onClick={() => onOpenChange(false)}>Done</Button>}>
    {session ? <AdultSwitch session={session} workspace={workspace} /> : null}
    <Tabs value={tab} onChange={setTab} items={TABS} variant="underline" ariaLabel="Settings" />
    <div className="min-h-0 flex-1 overflow-y-auto pr-1">
      {!session
        ? <LoadingLine what="the settings" />
        : tab === 'pictures' ? <PicturesTab session={session} adult={adult} />
        : tab === 'video' ? <VideoTab session={session} adult={adult} />
        : <ScriptTab session={session} adult={adult} workspace={workspace} />}
    </div>
  </Modal>
}

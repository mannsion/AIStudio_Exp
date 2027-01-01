import { type Camera, cameraOf } from './cameras'
import {
  type Character, type Lane, LAYERS, type LayerId, type LiveState, type Metric, type Run, type RunFile, type RunStatus, type StageBadge,
  CHARACTER_STAGES, type StageId, STAGE_LABELS, STAGES, type Step, UPSTREAM, isStale, madeInOldOrder, pickedRun, stageBadge,
} from '../contracts/types'

/**
 * What the Characters screens show, worked out from the stored character and its live state: pure, so the tree, the home page
 * and the studio agree, and tested in tests/characters/client-view.test.ts.
 */

export const BADGE_LABELS: Record<StageBadge, string> = {
  empty: 'Not made yet', queued: 'Waiting', running: 'Working', done: 'Done', stale: 'Out of date', failed: 'Failed',
}

export const LANE_LABELS: Record<Lane, string> = { app: 'App', comfyui: 'ComfyUI', engine: 'Engine', anatomy: 'Anatomy', vision: 'Vision' }

export const RUN_STATUS_LABELS: Record<RunStatus, string> = { queued: 'Waiting', running: 'Working', done: 'Done', failed: 'Failed', cancelled: 'Stopped' }

/** How many of the ten stages are done (out-of-date ones are not). */
export function doneCount(stages: Record<StageId, StageBadge>): number {
  return STAGES.filter((stage) => stages[stage] === 'done').length
}

/** Whether anything is waiting or working. */
export function isBusy(stages: Record<StageId, StageBadge>): boolean {
  return STAGES.some((stage) => stages[stage] === 'running' || stages[stage] === 'queued')
}

/** The character with its live run in place of its stored copy: the live one is newer while it works. */
export function withLive(character: Character, live: LiveState | null | undefined): Character {
  const run = live?.characterId === character.id ? live.run : null
  if (!run) return character
  const state = character.stages[run.stage]
  const index = state.runs.findIndex((item) => item.id === run.id)
  const runs = index < 0 ? [...state.runs, run] : state.runs.map((item, at) => at === index ? run : item)
  return { ...character, stages: { ...character.stages, [run.stage]: { ...state, runs } } }
}

export function badges(character: Character): Record<StageId, StageBadge> {
  return Object.fromEntries(STAGES.map((stage) => [stage, stageBadge(character, stage)])) as Record<StageId, StageBadge>
}

/** Whether the character has a sculpt to grow from (made or brought in). */
export function hasSculpt(character: Character): boolean {
  return pickedRun(character, 'sculpt')?.status === 'done'
}

export type RunAll = { from: StageId | null; reason: string | null }

/**
 * Run all: from the first stage that is empty, failed or out of date through the rig (Motion is made when asked, since it needs words or a video). Without a description the stages that draw
 * (design, views) cannot run, so with a sculpt it starts after the sculpt; without either it cannot start.
 */
export function runAllPlan(character: Character): RunAll {
  const states = badges(character)
  const described = character.brief.description.trim().length > 0
  const sculpt = hasSculpt(character)
  if (!described && !sculpt) return { from: null, reason: 'Describe the character first, or bring in a sculpt' }
  const first = CHARACTER_STAGES.indexOf(described ? 'design' : 'skeleton')
  const from = CHARACTER_STAGES.slice(first).find((stage) => states[stage] === 'empty' || states[stage] === 'failed' || states[stage] === 'stale') ?? null
  if (!from) return { from: null, reason: 'Every stage is done' }
  return { from, reason: null }
}

/** A run's newest-first place among every run of a stage. */
export function newestFirst(runs: readonly Run[]): Run[] {
  return [...runs].sort((a, b) => b.createdAt - a.createdAt)
}

/** The run a stage shows: the working one, else the picked one, else its newest. */
export function shownRun(character: Character, stage: StageId): Run | null {
  const runs = character.stages[stage].runs
  return runs.find((run) => run.status === 'running') ?? pickedRun(character, stage) ?? runs.at(-1) ?? null
}

/**
 * The run the studio's centre and inspector show: the one the user chose to look at while it exists, else the picked finished run (it
 * stays in view while a new run works), else the working or newest run.
 */
export function runToShow(character: Character, stage: StageId, chosen: string): Run | null {
  const chosenRun = chosen ? character.stages[stage].runs.find((run) => run.id === chosen) : undefined
  if (chosenRun) return chosenRun
  const picked = pickedRun(character, stage)
  return picked?.status === 'done' ? picked : shownRun(character, stage)
}

/** The run of a stage that is working or waiting now, if any. */
export function activeRun(character: Character, stage: StageId): Run | null {
  const runs = character.stages[stage].runs
  return runs.find((run) => run.status === 'running') ?? runs.find((run) => run.status === 'queued') ?? null
}

/**
 * The picture a character's card shows: the picked design's picture, else the newest look sheet of any finished run, else none.
 */
export function cardPicture(character: Character): { stage: StageId; runId: string; path: string } | null {
  const design = pickedRun(character, 'design')
  const concept = design?.files.find((file) => file.kind === 'image' && file.role === 'concept')
  if (design && concept) return { stage: 'design', runId: design.id, path: concept.path }
  let best: { stage: StageId; runId: string; path: string; at: number } | null = null
  for (const stage of STAGES) {
    for (const run of character.stages[stage].runs) {
      const look = run.status === 'done' ? lookOf(run) : null
      if (look && (!best || run.createdAt > best.at)) best = { stage, runId: run.id, path: look.path, at: run.createdAt }
    }
  }
  return best ? { stage: best.stage, runId: best.runId, path: best.path } : null
}

/** How long a run or step took, or has taken so far; null before it started. */
export function elapsed(item: { startedAt: number | null; endedAt: number | null }, now: number): number | null {
  if (item.startedAt === null) return null
  return Math.max(0, (item.endedAt ?? now) - item.startedAt)
}

/** "Out of date: made from an older Sculpt" — the first stage it read that was picked differently since; null when current. */
export function staleReason(character: Character, run: Run): string | null {
  if (!isStale(character, run)) return null
  if (madeInOldOrder(run)) return run.stage === 'skin' ? 'Out of date: made before the muscle and fat, in the old order' : 'Out of date: made from a skin, in the old order'
  for (const stage of UPSTREAM[run.stage]) {
    const picked = character.stages[stage].picked
    if (picked !== null && run.from[stage] !== undefined && run.from[stage] !== picked) return `Out of date: made from an older ${STAGE_LABELS[stage].toLowerCase()}`
  }
  return null
}

/** The step a working run is on: the running one, else the last that started. */
export function currentStep(run: Run): Step | null {
  return run.steps.find((step) => step.status === 'running') ?? [...run.steps].reverse().find((step) => step.startedAt !== null) ?? null
}

/** A run's progress 0–1: finished steps count whole, the running one by its own progress; null with no steps. */
export function runProgress(run: Run): number | null {
  if (!run.steps.length) return null
  let sum = 0
  for (const step of run.steps) sum += step.status === 'done' ? 1 : step.status === 'running' ? step.progress ?? 0 : 0
  return sum / run.steps.length
}

/** The files a run has of one role, or its one look picture. */
export const filesOf = (run: Run | null, role: string): RunFile[] => run?.files.filter((file) => file.role === role) ?? []
export const lookOf = (run: Run | null): RunFile | null => run?.files.find((file) => file.role === 'look' && file.kind === 'image') ?? null

/** One viewer layer: the run file it comes from and the `path` the viewer loads (the file's, with `#node=<name>` for one part of it). */
export type LayerSource = { layer: LayerId; label: string; stage: StageId; runId: string; file: RunFile; path: string; own: boolean }

export const LAYER_LABELS: Record<LayerId, string> = {
  mold: 'Mold', skeleton: 'Skeleton', bones: 'Bones', muscles: 'Muscle', fat: 'Fat', skin: 'Skin', hair: 'Hair', paint: 'Paint', character: 'Character',
}

/** What the skin layer is called while it is the flesh stage's fitted boundary. */
const BODY_LABEL = 'Body boundary'

/**
 * Which file of a run stands for each layer, best first (domain/files: several files share a layer, such as the skin's detail and
 * heat maps, or the sculpt beside its mold). Files with no layer (the raw sculpt) are never layers. The flesh stage's fitted body
 * boundary (`body`) is the skin layer until the skin stage makes the skin itself, which then takes its place.
 */
const LAYER_ROLES: Record<LayerId, readonly string[]> = {
  mold: ['mold', 'sculpt'], skeleton: ['skeleton'], bones: ['bones'], muscles: ['muscles'], fat: ['fat'], skin: ['skin-fine-mesh', 'skin', 'skin-detail', 'body'],
  hair: ['hair-fitted', 'hair-painted', 'hair'], paint: ['painted'], character: ['character'],
}
/** Layers a run may carry only as named parts of its `layers.glb` (the flesh stage's tissues and the body boundary they fill). */
const LAYERS_FILE_NODES: readonly LayerId[] = ['bones', 'muscles', 'fat', 'skin']

/** A run's own layers, by LAYER_ROLES; the painted skin is only its `skin` part when the run's painted hair is a layer of its own. */
function runLayers(run: Run): Map<LayerId, { file: RunFile; path: string }> {
  const out = new Map<LayerId, { file: RunFile; path: string }>()
  const meshes = run.files.filter((file) => file.kind === 'mesh')
  for (const layer of LAYERS) {
    for (const role of LAYER_ROLES[layer]) {
      const file = meshes.find((item) => item.role === role)
      if (file) { out.set(layer, { file, path: file.path }); break }
    }
  }
  const layersFile = meshes.find((file) => file.role === 'layers')
  if (layersFile) for (const layer of LAYERS_FILE_NODES) if (!out.has(layer)) out.set(layer, { file: layersFile, path: `${layersFile.path}#node=${layer}` })
  const painted = out.get('paint')
  if (painted && out.get('hair')?.file.role === 'hair-painted') out.set('paint', { ...painted, path: `${painted.file.path}#node=skin` })
  return out
}

/**
 * The viewer layers a stage shows: the mesh files of its run and of the picked runs of the stages before it, one per layer in
 * LAYERS order. A layer the stage's own run makes wins over an earlier stage's, and of the earlier stages the later one wins (they
 * are read in STAGES order). So the skin layer is the flesh stage's body boundary until the skin stage's skin, the hair layer is the skin's sculpted hair from the skin stage, the painted hair from paint, and the
 * hair stage's fitted hair from the hair stage on, once a picked hair run has it. `own` marks the run's own layers (shown at first).
 */
export function layerSources(character: Character, stage: StageId, run: Run | null): LayerSource[] {
  const found = new Map<LayerId, LayerSource>()
  const add = (source: Run, own: boolean) => {
    for (const [layer, { file, path }] of runLayers(source)) {
      if (!own && found.get(layer)?.own) continue
      found.set(layer, { layer, label: file.role === 'body' ? BODY_LABEL : LAYER_LABELS[layer], stage: source.stage, runId: source.id, file, path, own })
    }
  }
  for (const earlier of STAGES.slice(0, STAGES.indexOf(stage))) {
    const picked = pickedRun(character, earlier)
    if (picked) add(picked, false)
  }
  if (run) add(run, true)
  // the rigged character carries its hair inside: an earlier hair layer would only draw it twice
  if (found.get('character')?.own) found.delete('hair')
  return LAYERS.flatMap((layer) => found.get(layer) ?? [])
}

/**
 * The layers shown at first: the run's own, else the latest earlier one. The skin stage's skin shows over the fat it covers. The
 * hair stage's hair shows on the head it was fitted to: the painted skin, else the skin.
 */
export function defaultVisible(sources: readonly LayerSource[], stage?: StageId): Set<LayerId> {
  const own = sources.filter((source) => source.own)
  const shown = new Set((own.length ? own : sources.slice(-1)).map((source) => source.layer))
  if (stage === 'skin' && own.some((source) => source.layer === 'skin') && sources.some((source) => source.layer === 'fat')) shown.add('fat')
  if (stage === 'hair' && own.some((source) => source.layer === 'hair')) {
    const head = sources.find((source) => source.layer === 'paint') ?? sources.find((source) => source.layer === 'skin')
    if (head) shown.add(head.layer)
  }
  return shown
}

/**
 * A layer's opacity at first: over the flesh stage's bones and muscle the fat and the body boundary start see-through, so what grew
 * under them shows (opaque fat hid every muscle the page was opened to look at); the skin stage's skin starts half see-through, so
 * the fat under it shows.
 */
export function defaultOpacity(stage: StageId, layer: LayerId): number {
  if (stage === 'skin') return layer === 'skin' ? 0.5 : 1
  if (stage !== 'flesh') return 1
  return layer === 'fat' ? 0.3 : layer === 'skin' ? 0.2 : 1
}

export type Shading = 'clay' | 'color' | 'deviation' | 'trust'
export const SHADING_LABELS: Record<Shading, string> = { clay: 'Clay', color: 'Colour', deviation: 'Deviation', trust: 'Trust' }

/** The layers whose meshes carry colours of their own: the anatomy's parts, the painted skin and hair, the rigged character. */
const COLOURED: ReadonlySet<LayerId> = new Set(['bones', 'muscles', 'fat', 'paint', 'character'])

/**
 * The shadings a run has something to show in: clay for any mesh, colour when a layer carries colours (a bare skin or mold in
 * "colour" is only white), the heat maps when the skin stage wrote them.
 */
export function shadings(run: Run | null, sources: readonly LayerSource[]): Shading[] {
  if (!sources.length) return []
  const out: Shading[] = sources.some((source) => COLOURED.has(source.layer)) ? ['clay', 'color'] : ['clay']
  if (filesOf(run, 'deviation').some((file) => file.kind === 'mesh')) out.push('deviation')
  if (filesOf(run, 'trust').some((file) => file.kind === 'mesh')) out.push('trust')
  return out
}

/** The grow plays bones, muscle, fat, skin, then hair, of those present. */
export function growOrder(sources: readonly LayerSource[]): LayerId[] {
  const present = new Set(sources.map((source) => source.layer))
  return (['bones', 'muscles', 'fat', 'skin', 'hair'] as const).filter((layer) => present.has(layer))
}

/** Compare puts the mold against the skin: both must exist. */
export function comparePair(sources: readonly LayerSource[]): { left: LayerId; right: LayerId } | null {
  const present = new Set(sources.map((source) => source.layer))
  return present.has('mold') && present.has('skin') ? { left: 'mold', right: 'skin' } : null
}

/** Metrics in their groups, in the order the groups first appear. */
export function groupMetrics(metrics: readonly Metric[]): { group: string; metrics: Metric[] }[] {
  const groups = new Map<string, Metric[]>()
  for (const metric of metrics) {
    const key = metric.group || 'Other'
    groups.set(key, [...groups.get(key) ?? [], metric])
  }
  return [...groups].map(([group, list]) => ({ group, metrics: list }))
}

/** A number as people read it: up to three significant decimals, no trailing zeros. */
export function formatNumber(value: number): string {
  if (!Number.isFinite(value)) return String(value)
  const abs = Math.abs(value)
  const digits = abs >= 100 ? 1 : abs >= 1 ? 2 : 3
  return String(Number(value.toFixed(digits)))
}

/** A setting's value as text. */
export function formatParam(value: unknown): string {
  if (value === null || value === undefined) return 'none'
  if (typeof value === 'boolean') return value ? 'on' : 'off'
  if (typeof value === 'number') return formatNumber(value)
  if (typeof value === 'string') return value || '(empty)'
  return JSON.stringify(value)
}

/** The activity strip's lines: each run of a stage newest first, with its steps in order. */
export function activity(runs: readonly Run[]): { run: Run; steps: Step[] }[] {
  return newestFirst(runs).map((run) => ({ run, steps: run.steps }))
}

/**
 * Each view's place on the top-down ring, from its camera (domain/cameras): azimuth from the front toward the subject's left, and
 * elevation. A raised camera that shares its azimuth with an eye-level one (the high front diagonals) sits on the inner ring, so the
 * two never cover each other. A view whose id names no camera is left off the ring (`camera: null`) and shown under it.
 */
export function viewPlacement(ids: readonly string[]): { id: string; camera: Camera | null; azimuth: number; elevation: number; inner: boolean }[] {
  const known = ids.map((id) => ({ id, camera: cameraOf(id) }))
  return known.map(({ id, camera }) => {
    if (!camera) return { id, camera: null, azimuth: 0, elevation: 0, inner: false }
    const inner = known.some((other) => other.camera && other.camera !== camera && other.camera.azimuthDeg === camera.azimuthDeg && other.camera.elevationDeg < camera.elevationDeg)
    return { id, camera, azimuth: camera.azimuthDeg, elevation: camera.elevationDeg, inner }
  })
}

/** What the views page shows of each camera: the view in the character's own colours, the copy the sculptor reads, or its guide. */
export type ViewsShow = 'views' | 'sculptor' | 'guides'
export const VIEWS_SHOW_LABELS: Record<ViewsShow, string> = { views: 'Views', sculptor: 'For the sculptor', guides: 'Guides' }
export const isViewsShow = (value: string): value is ViewsShow => value === 'views' || value === 'sculptor' || value === 'guides'

/**
 * A views run's pictures as the page shows them, one per camera in the run's own order: `views` is each camera's picture in the
 * character's own colours (its `reference`, else its `view` for a run that kept none), `sculptor` the copy Pixal3D reads (the
 * `view`: dark hair and eyes lifted so their shape can be read), `guides` the guide it was drawn to; a camera that lacks the asked
 * picture shows its view. `has` says which choices the run can show at all (a choice that would show nothing new is off).
 */
export function viewPictures(files: readonly RunFile[], show: ViewsShow): { shown: { view: RunFile; file: RunFile }[]; has: Record<ViewsShow, boolean> } {
  const pictures = (role: string) => new Map(files.filter((file) => file.kind === 'image' && file.role === role && file.view).map((file) => [file.view!, file]))
  const references = pictures('reference')
  const guides = pictures('guide')
  const views = files.filter((file) => file.kind === 'image' && file.role === 'view')
  const pick = (view: RunFile) => (show === 'views' ? references.get(view.view ?? '') : show === 'guides' ? guides.get(view.view ?? '') : undefined) ?? view
  return {
    shown: views.map((view) => ({ view, file: pick(view) })),
    has: { views: views.length > 0, sculptor: views.some((view) => references.has(view.view ?? '')), guides: views.some((view) => guides.has(view.view ?? '')) },
  }
}

/** The stages whose point is their colours: they open in colour and keep their own shading choice. */
export const isPaintedStage = (stage: StageId) => stage === 'paint' || stage === 'hair' || stage === 'rig' || stage === 'motion'

/** The shading a stage opens in until the user chooses one there: colour where the stage's point is its colours (paint, hair, rig, motion), clay elsewhere. */
export const defaultShading = (stage: StageId): Shading => isPaintedStage(stage) ? 'color' : 'clay'

/**
 * What the hair stage's centre shows of a run: `fitted` the 3D view with the hair on the character's head (the run has the fitted
 * hair, role `hair-fitted`); `drawn` the hair on the model's own head (`hair-proxy`) beside the picture the model saw and drew
 * (`hair-preview`), either of them missing when the run has not kept it; `nothing` a finished run that made nothing, with the words
 * its steps ended on (the bald sculpt's sentence); `none` a run with nothing to show yet, or no run.
 */
export type HairShown =
  | { kind: 'fitted' }
  | { kind: 'drawn'; proxy: RunFile | null; preview: RunFile | null }
  | { kind: 'nothing'; note: string }
  | { kind: 'none' }

export function hairShown(run: Run | null): HairShown {
  if (!run) return { kind: 'none' }
  if (run.files.some((file) => file.role === 'hair-fitted' && file.kind === 'mesh')) return { kind: 'fitted' }
  const proxy = run.files.find((file) => file.role === 'hair-proxy' && file.kind === 'mesh') ?? null
  const preview = run.files.find((file) => file.role === 'hair-preview' && file.kind === 'image') ?? null
  if (proxy || preview) return { kind: 'drawn', proxy, preview }
  if (run.status === 'done' && !run.files.length) return { kind: 'nothing', note: run.steps.findLast((step) => step.note)?.note ?? 'This run made nothing.' }
  return { kind: 'none' }
}

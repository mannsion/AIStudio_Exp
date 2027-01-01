import { Download, Heart, Star } from 'lucide-react'
import type { ComponentType, ReactNode } from 'react'
import type { ToolSummary } from '~/components/agent-chat/turn-log'
import { Badge } from '~/components/ui/badge'
import { EmptyState } from '~/components/ui/empty-state'
import { compactNumber } from '~/lib/format'
import { cn } from '~/lib/utils'

/**
 * How the image agent's tool results read in the turn dialog and the scout window: search hits as cards, a survey of
 * model pages, a model page with its versions, examples, fit and notes, research notes, an installed download, a judge's
 * verdict with what changed, a model switch, a memory change. Anything a view does not know falls back to the raw result
 * the dialog keeps underneath.
 */

export type ToolViewProps = { output: Record<string, unknown>; input: Record<string, unknown>; onOpenLink?: (route: string) => void }
export type ToolView = ComponentType<ToolViewProps>

type Json = Record<string, unknown>
const list = (value: unknown): Json[] => Array.isArray(value) ? value.filter((item): item is Json => Boolean(item) && typeof item === 'object') : []
const texts = (value: unknown): string[] => Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : []
const str = (value: unknown) => typeof value === 'string' ? value : value == null ? '' : String(value)
const count = (value: unknown) => typeof value === 'number' ? compactNumber(value) : null

function PageLink({ route, onOpenLink, children }: { route: string; onOpenLink?: (route: string) => void; children: ReactNode }) {
  return onOpenLink
    ? <button type="button" onClick={() => onOpenLink(route)} className="min-w-0 truncate text-left font-medium underline-offset-2 hover:text-primary hover:underline" title="Open in the Model Library">{children}</button>
    : <span className="min-w-0 truncate font-medium">{children}</span>
}

/** Downloads, rating and likes as small figures. */
function Reception({ item }: { item: Json }) {
  return <>
    {count(item.downloads) ? <span className="flex items-center gap-0.5 text-[10px] text-muted-foreground"><Download className="size-3" />{count(item.downloads)}</span> : null}
    {typeof item.rating === 'number' && item.rating > 0 ? <span className="flex items-center gap-0.5 text-[10px] text-muted-foreground"><Star className="size-3" />{item.rating.toFixed(1)}</span> : null}
    {count(item.likes) ? <span className="flex items-center gap-0.5 text-[10px] text-muted-foreground"><Heart className="size-3" />{count(item.likes)}</span> : null}
  </>
}

const verdictTone = (verdict: string) => verdict === 'recommended' ? 'good' : verdict === 'promising' ? 'accent' : 'bad'
/** A model ref (`civitai:257749`) as its Model Library route (`civitai/257749`). */
const pageOf = (ref: unknown) => str(ref).replace(':', '/')

/** `search_store` / `catalog_search`: the hits, with the line searched; a search saved before lines named its families instead. */
const SearchView: ToolView = ({ output, onOpenLink }) => {
  const hits = list(output.hits)
  const filters = (output.filters ?? {}) as Json
  const scope = str(output.line) || texts(filters.family).slice(0, 4).join(', ')
  const sort = str(output.sort ?? filters.sort)
  if (!hits.length) return <p className="text-small text-muted-foreground">No results{scope ? ` for ${scope}` : ''}.</p>
  return <div className="space-y-1">
    <p className="text-[10px] text-muted-foreground">{typeof output.total === 'number' ? `${hits.length} of ${output.total}` : `${hits.length} found`}{sort ? ` · ${sort}` : ''}{scope ? ` · ${scope}` : ''}</p>
    <ul className="divide-y divide-border/60 rounded-md border border-border/70">
      {hits.map((hit) => <li key={str(hit.ref) || `${hit.source}/${hit.id}`} className="flex items-center gap-2 px-2 py-1.5 text-small">
        <PageLink route={str(hit.page)} onOpenLink={onOpenLink}>{str(hit.name)}</PageLink>
        <span className="ml-auto flex shrink-0 items-center gap-1">
          {hit.notes ? <Badge tone="accent">{str(hit.notes)}</Badge> : null}
          {hit.installed ? <Badge tone="good">installed</Badge> : null}
          {hit.nsfw ? <Badge tone="warn">adult</Badge> : null}
          {hit.fit ? <Badge>{str(hit.fit)}</Badge> : null}
          {hit.base ?? hit.baseModel ? <Badge>{str(hit.base ?? hit.baseModel)}</Badge> : null}
          <Reception item={hit} />
        </span>
      </li>)}
    </ul>
  </div>
}

/** `survey_models`: each page at a glance (what its examples show, the settings they agree on, the LoRAs they use, notes); a left-out or unread page says why. */
const SurveyView: ToolView = ({ output, onOpenLink }) => {
  const models = list(output.models)
  if (!models.length) return null
  return <ul className="space-y-1.5">{models.map((model) => <li key={str(model.ref)} className="space-y-0.5 rounded-md border border-border/70 p-2 text-[11px]">
    <div className="flex flex-wrap items-center gap-1.5">
      <PageLink route={pageOf(model.ref)} onOpenLink={onOpenLink}>{str(model.name) || str(model.ref)}</PageLink>
      {model.installed ? <Badge tone="good">installed</Badge> : null}
      {model.nsfw ? <Badge tone="warn">adult</Badge> : null}
      {model.fit ? <Badge>{str(model.fit)}</Badge> : null}
      {model.base ? <Badge>{str(model.base)}</Badge> : null}
      <Reception item={model} />
    </div>
    {model.error || model.left_out ? <p className={model.error ? 'text-destructive' : 'text-muted-foreground'}>{str(model.error ?? model.left_out)}</p> : <>
      {model.themes ? <p className="text-muted-foreground"><span className="text-foreground">Examples:</span> {str(model.themes)}</p> : null}
      {model.settings ? <p className="text-muted-foreground"><span className="text-foreground">Settings:</span> {str(model.settings)}</p> : null}
      {model.loras_used ? <p className="text-muted-foreground"><span className="text-foreground">LoRAs:</span> {str(model.loras_used)}</p> : null}
      {list(model.notes).map((note, index) => <p key={index} className="flex items-center gap-1.5"><Badge tone={verdictTone(str(note.verdict))}>{str(note.verdict)}</Badge><span className="truncate text-muted-foreground">{str(note.topic)}</span></p>)}
    </>}
  </li>)}</ul>
}

/** `research_notes`: each note's verdict, model, topic and reasons. */
const NotesView: ToolView = ({ output, onOpenLink }) => {
  const notes = list(output.notes)
  if (!notes.length) return <EmptyState variant="inline" title="No notes yet." />
  return <ul className="space-y-1.5">{notes.map((note, index) => <li key={index} className="space-y-0.5 rounded-md border border-border/70 p-2 text-[11px]">
    <div className="flex flex-wrap items-center gap-1.5">
      <Badge tone={verdictTone(str(note.verdict))}>{str(note.verdict)}</Badge>
      <PageLink route={pageOf(note.ref)} onOpenLink={onOpenLink}>{str(note.model) || str(note.ref)}</PageLink>
      <span className="text-muted-foreground">{str(note.topic)}</span>
      {typeof note.strength === 'number' ? <Badge>strength {note.strength}</Badge> : null}
    </div>
    <p className="break-words text-muted-foreground">{str(note.why)}</p>
    {note.prompting ? <p className="break-words">{str(note.prompting)}</p> : null}
  </li>)}</ul>
}

/** `library_models`: what the session's line has installed. */
const LibraryView: ToolView = ({ output }) => {
  const models = list(output.models)
  const loras = list(output.loras)
  const more = (value: unknown) => typeof value === 'number' ? ` (+${value})` : ''
  return <div className="space-y-0.5 text-[11px]">
    <p className="text-muted-foreground">{models.length}{more(output.more_models)} models · {loras.length}{more(output.more_loras)} LoRAs{output.line ? ` · ${str(output.line)}` : ''}</p>
    {models.length ? <p className="break-words">{models.map((item) => str(item.title)).join(' · ')}</p> : null}
    {loras.length ? <p className="break-words text-muted-foreground">{loras.map((item) => str(item.title)).join(' · ')}</p> : null}
  </div>
}

const fitTone = (level: string) => level === 'native' ? 'good' : level === 'compatible' ? 'accent' : 'bad'

const PageView: ToolView = ({ output, onOpenLink }) => {
  const versions = list(output.versions)
  const examples = list(output.examples)
  const notes = list(output.notes)
  const version = (output.version ?? null) as Json | null
  const fits = list(version?.fits).filter((fit) => fit.level !== 'incompatible')
  return <div className="space-y-2 rounded-md border border-border/70 p-2.5">
    <div className="flex flex-wrap items-center gap-1.5">
      <PageLink route={str(output.page)} onOpenLink={onOpenLink}>{str(output.name)}</PageLink>
      {output.creator ? <span className="text-[11px] text-muted-foreground">by {str(output.creator)}</span> : null}
      {output.kind ? <Badge>{str(output.kind)}</Badge> : null}
      {version?.installed ? <Badge tone="good">installed</Badge> : null}
      {output.nsfw ? <Badge tone="warn">adult</Badge> : null}
      {count(output.downloads) ? <span className="flex items-center gap-0.5 text-[10px] text-muted-foreground"><Download className="size-3" />{count(output.downloads)}</span> : null}
    </div>
    <div className="flex flex-wrap gap-1">
      {output.usable === false ? <Badge tone="bad">not for {str(output.line) || 'this line'}</Badge> : output.line ? <Badge>{str(output.line)}</Badge> : null}
      {fits.length ? fits.map((fit) => <Badge key={str(fit.target)} tone={fitTone(str(fit.level))}>fits {str(fit.target).replace('comfyui/', '')}</Badge>) : <Badge tone="bad">fits none of the engines</Badge>}
    </div>
    {notes.length ? <div className="space-y-0.5">{notes.map((note, index) => <p key={index} className="flex items-center gap-1.5 text-[11px]"><Badge tone={verdictTone(str(note.verdict))}>{str(note.verdict)}</Badge><span className="truncate text-muted-foreground">{str(note.topic)}: {str(note.why)}</span></p>)}</div> : null}
    {output.text ? <details><summary className="cursor-pointer text-[11px] text-muted-foreground hover:text-foreground">The page</summary><p className="mt-1 max-h-48 overflow-y-auto whitespace-pre-wrap break-words text-[11px] text-muted-foreground">{str(output.text)}</p></details> : null}
    {versions.length ? <div className="space-y-0.5">{versions.slice(0, 4).map((item) => <p key={str(item.id)} className="truncate text-[11px] text-muted-foreground">
      <span className="text-foreground">{str(item.name)}</span>{item.baseModel ? ` · ${str(item.baseModel)}` : ''}{typeof item.size === 'number' ? ` · ${(item.size / 1e9).toFixed(1)} GB` : ''}{texts(item.triggerWords).length ? ` · triggers: ${texts(item.triggerWords).slice(0, 4).join(', ')}` : ''}{item.earlyAccess ? ' · early access' : ''}
    </p>)}</div> : null}
    {examples.length ? <details><summary className="cursor-pointer text-[11px] text-muted-foreground hover:text-foreground">{examples.length} example {examples.length === 1 ? 'prompt' : 'prompts'}</summary>
      <ul className="mt-1 space-y-1.5">{examples.map((example, index) => <li key={index} className="rounded bg-muted/40 p-1.5 text-[11px]">
        <p className="break-words">{str(example.prompt)}</p>
        {example.settings ? <p className="mt-0.5 text-muted-foreground">{str(example.settings)}</p> : null}
      </li>)}</ul>
    </details> : null}
  </div>
}

const DownloadView: ToolView = ({ output }) => {
  const installed = list(output.installed)
  return <div className="space-y-1">
    {installed.length ? installed.map((item) => <p key={str(item.name)} className="flex items-center gap-1.5 text-small"><Badge tone="good">{str(item.kind)}</Badge><span className="font-mono text-[11px]">{str(item.name)}</span></p>)
      : <p className="text-small text-muted-foreground">{str(output.note) || 'Installed.'}</p>}
  </div>
}

const scoreTone = (score: number) => score >= 9 ? 'good' : score >= 7 ? 'accent' : score >= 5 ? 'warn' : 'bad'

/** `rate`: a verdict against the goal and the session's rules. */
const JudgeView: ToolView = ({ output }) => {
  const score = typeof output.score === 'number' ? output.score : null
  if (score === null) return null
  const section = (title: string, items: string[], tone: string) => items.length ? <div><p className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">{title}</p><ul className={cn('mt-0.5 list-disc space-y-0.5 pl-4 text-[11px]', tone)}>{items.map((item, index) => <li key={index}>{item}</li>)}</ul></div> : null
  return <div className="space-y-2 rounded-md border border-border/70 p-2.5">
    <div className="flex flex-wrap items-center gap-2">
      <Badge tone={scoreTone(score)} className="px-2 font-mono text-ui font-semibold tabular-nums">{score}/10</Badge>
      {output.made_with ? <span className="truncate text-[10px] text-muted-foreground">{str(output.made_with)}</span> : null}
    </div>
    {output.verdict ? <p className="text-small">{str(output.verdict)}</p> : null}
    {section('Problems', texts(output.problems), 'text-destructive')}
    {section('Fixes', texts(output.fixes), '')}
    {section('Right', texts(output.strengths), 'text-muted-foreground')}
  </div>
}

/** `generate` / `edit`: what the running task made of the image (its score, the rater's problems and fixes, what moved it, what to try next) and the knowledge it applied. */
const ImageResultView: ToolView = ({ output }) => {
  const note = str(output.task)
  const applied = str(output.knowledge)
  if (!note && !applied) return null
  return <div className="space-y-1.5">
    {applied ? <p className="text-[11px] text-muted-foreground">{applied}</p> : null}
    {note ? <div className="space-y-1 rounded-md border border-border/70 p-2 text-[11px] leading-relaxed">{note.split('\n').filter(Boolean).map((line, index) => <p key={index} className={index === 0 ? 'font-medium text-foreground' : 'text-muted-foreground'}>{line}</p>)}</div> : null}
  </div>
}

/** `models` with `detail`: one installed model's or LoRA's page as the agent read it. */
const ModelPageView: ToolView = ({ output }) => {
  const examples = list(output.examples)
  const triggers = texts(output.trigger_words)
  return <div className="space-y-1.5 rounded-md border border-border/70 p-2.5 text-[11px]">
    <p className="flex flex-wrap items-center gap-1.5"><span className="text-small font-medium">{str(output.title)}</span>{output.creator ? <span className="text-muted-foreground">by {str(output.creator)}</span> : null}{output.base_model ? <Badge>{str(output.base_model)}</Badge> : null}</p>
    {triggers.length ? <p className="text-muted-foreground">Trigger words: {triggers.join(', ')}</p> : null}
    {output.companion ? <p className="text-muted-foreground">{str(output.companion)}</p> : null}
    {output.text ? <details><summary className="cursor-pointer text-muted-foreground hover:text-foreground">The page</summary><p className="mt-1 max-h-48 overflow-y-auto whitespace-pre-wrap break-words text-muted-foreground">{str(output.text)}</p></details> : null}
    {examples.length ? <details><summary className="cursor-pointer text-muted-foreground hover:text-foreground">{examples.length} example {examples.length === 1 ? 'prompt' : 'prompts'}</summary>
      <ul className="mt-1 space-y-1.5">{examples.map((example, index) => <li key={index} className="rounded bg-muted/40 p-1.5"><p className="break-words">{str(example.prompt)}</p>{example.settings ? <p className="mt-0.5 text-muted-foreground">{str(example.settings)}</p> : null}</li>)}</ul>
    </details> : null}
  </div>
}

/** `use_model` / `use_engine`: the switch result (still reported with `now`/`was`, as `configure_images` used to). */
const UseModelView: ToolView = ({ output }) => output.now
  ? <div className="space-y-0.5 text-small"><p><span className="text-muted-foreground">Now: </span>{str(output.now)}{output.steps ? <span className="text-muted-foreground"> · {str(output.steps)} steps</span> : null}</p><p className="text-[11px] text-muted-foreground">was {str(output.was)}</p></div>
  : null

/** `models`: the engines/models/LoRAs query result (formerly `list_models`). */
const ModelsView: ToolView = ({ output, input, onOpenLink }) => {
  const engines = list(output.engines)
  const inUse = (output.in_use ?? {}) as Json
  if (!output.engines && output.title) return <ModelPageView output={output} input={input} onOpenLink={onOpenLink} /> // models(detail: <name>)
  return <div className="space-y-1 text-[11px]">
    {inUse.summary ? <p><span className="text-muted-foreground">In use: </span>{str(inUse.summary)}</p> : null}
    {engines.map((engine) => {
      const models = list(engine.models).length + (typeof engine.more_models === 'number' ? engine.more_models : 0)
      const loras = list(engine.loras).length + (typeof engine.more_loras === 'number' ? engine.more_loras : 0)
      const counts = engine.matching ? `${models} of ${str(engine.installed_models)} models · ${loras} of ${str(engine.installed_loras)} LoRAs match "${str(engine.matching)}"` : `${models} models · ${loras} LoRAs`
      return <p key={str(engine.id)} className="text-muted-foreground"><span className="text-foreground">{str(engine.label)}</span> · {counts}{engine.unavailable ? ' · unavailable' : ''}</p>
    })}
  </div>
}

/** `add_base_lora` / `add_lora_group` / `set_lora_step` / `remove_lora` / `clear_loras`: the LoRA tree after the change. */
const LoraTreeView: ToolView = ({ output }) => output.ok === true
  ? <div className="space-y-0.5 text-[11px]"><p className="font-mono text-muted-foreground">{str(output.loras) || 'No LoRAs.'}</p>{output.warning ? <p className="text-amber-700 dark:text-amber-400">{str(output.warning)}</p> : null}</div>
  : null

/** `loop` / `learn` / `stop_task`: what the task is, whether it rates and learns, and anything the agent was told about it. */
const TaskView: ToolView = ({ output }) => {
  const lines = [
    output.summary ? str(output.summary) : '',
    output.replaced ? `Replaced ${str(output.replaced)}.` : '',
    output.note ? str(output.note) : '',
  ].filter(Boolean)
  return lines.length ? <div className="space-y-0.5 text-[11px] text-muted-foreground">{lines.map((line, index) => <p key={index}>{line}</p>)}</div> : null
}

/** `try_loras`: the combination tried with its scores, then the leaderboard, best first, and those left out. */
const LoraSearchView: ToolView = ({ output }) => {
  const tried = output.tried && typeof output.tried === 'object' && !Array.isArray(output.tried) ? output.tried as Record<string, unknown> : null
  const board = texts(output.leaderboard)
  return <div className="space-y-1.5">
    {output.started ? <p className="text-[11px] text-muted-foreground">{str(output.started)}</p> : null}
    {tried ? <p className="text-small">{str(tried.loras)}: <span className="font-medium">{tried.inert ? 'does nothing on this engine' : `${str(tried.mean)}/10`}</span>{Array.isArray(tried.scores) ? <span className="text-muted-foreground"> ({tried.scores.join(', ')})</span> : null}</p> : null}
    {output.left_out ? <p className="text-[11px] text-muted-foreground">Left out {str(output.left_out)}</p> : null}
    {output.winner ? <p className="text-small font-medium">Winner: {str(output.winner)}</p> : null}
    {output.setup ? <p className="text-[11px] text-muted-foreground">{str(output.setup)}</p> : null}
    {board.length ? <ol className="space-y-0.5 rounded-md border border-border/70 p-2 font-mono text-[10.5px]">{board.map((line) => <li key={line} className="break-words">{line}</li>)}</ol> : null}
  </div>
}

const ReportView: ToolView = ({ output }) => output.report
  ? <p className="whitespace-pre-wrap break-words rounded bg-muted/40 p-2 text-small">{str(output.report)}</p>
  : <p className="text-small text-muted-foreground">{str(output.status) === 'running' ? 'Still working.' : str(output.error) || str(output.status)}</p>

export const IMAGE_TOOL_VIEWS: Record<string, ToolView> = {
  // The model scout's own tools: searches, a survey, a model's page, what is installed, research notes, a finished download.
  search_store: SearchView, catalog_search: SearchView, survey_models: SurveyView, read_store_page: PageView, library_models: LibraryView,
  research_notes: NotesView, note_model: ({ output }) => output.noted ? <p className="text-small">{str(output.noted)}</p> : null,
  download_model: DownloadView, scout_report: ReportView,
  // The image-session toolset.
  generate: ImageResultView, edit: ImageResultView,
  rate: JudgeView, use_model: UseModelView, use_engine: UseModelView, models: ModelsView,
  add_base_lora: LoraTreeView, add_lora_group: LoraTreeView, set_lora_step: LoraTreeView, remove_lora: LoraTreeView, clear_loras: LoraTreeView,
  loop: TaskView, learn: TaskView, stop_task: TaskView, try_loras: LoraSearchView,
}

const quoted = (value: unknown, max = 70) => { const text = str(value).replace(/\s+/g, ' ').trim(); return `“${text.length > max ? `${text.slice(0, max - 1)}…` : text}”` }
/** A model file's name without its folders; a title (which may hold slashes, "Krea2/Flux · v1") stays whole. */
const file = (value: unknown) => /\.(safetensors|ckpt|pt|pth|bin|gguf)$/i.test(str(value)) ? str(value).split('/').pop() ?? '' : str(value)

/** The image agent's tool calls in plain words, one line each in the chat's timeline. */
export const IMAGE_TOOL_SUMMARIES: Record<string, ToolSummary> = {
  generate: ({ input, running }) => {
    const count = typeof input.count === 'number' && input.count > 1 ? ` ${input.count} images of` : ''
    const named = input.label ?? input.prompt
    const on = input.engine ? ` on ${str(input.engine)}` : ''
    return named === undefined ? `${running ? 'Generating' : 'Generated'} ${count ? `${input.count} images` : 'an image'}${on}` : `${running ? 'Generating' : 'Generated'}${count} ${quoted(named)}${on}`
  },
  edit: ({ input, running }) => `${running ? 'Editing' : 'Edited'}: ${quoted(input.instruction)}`,
  look: () => 'Looked at the image',
  find: ({ input, output }) => `Searched the gallery${input.query ? ` for ${quoted(input.query, 40)}` : ''}${typeof output?.total === 'number' ? ` · ${output.total} found` : ''}`,
  select: () => 'Made an earlier image current',
  use_model: ({ input, output, running }) => running ? `Switching to ${file(input.model) || str(input.engine) || 'another setup'}…` : output?.unchanged ? `Already using ${str(output.now)}` : output?.now ? `Switched to ${str(output.now)}` : `Use model ${file(input.model) || str(input.engine)}`,
  use_engine: ({ input, output, running }) => running ? `Switching to ${str(input.engine)}…` : output?.now ? `Switched to ${str(output.now)}` : `Use engine ${str(input.engine)}`,
  add_base_lora: ({ input }) => `Added LoRA ${file(input.name)}${typeof input.strength === 'number' ? ` at ${input.strength}` : ''}`,
  add_lora_group: ({ input }) => `Added a LoRA group: ${str(input.names)}`,
  set_lora_step: ({ input }) => `Changed LoRA step ${str(input.position)}${typeof input.strength === 'number' ? ` to ${input.strength}` : ''}`,
  remove_lora: ({ input }) => `Removed LoRA ${input.name ? file(input.name) : `step ${str(input.position)}`}`,
  clear_loras: () => 'Cleared the LoRAs',
  models: ({ input, output }) => input.detail ? `Read the page of ${output?.title ? str(output.title) : file(input.detail)}` : `Listed the installed models${input.engine ? ` on ${str(input.engine)}` : ''}${input.query ? ` for ${quoted(input.query, 40)}` : ''}`,
  loop: ({ input, output }) => {
    if (output?.ok === false && Array.isArray(output.loras_in_use)) return `Asked whether the LoRAs in use suit ${quoted(input.goal)}`
    const kind = output?.learning === true ? 'learning loop' : output?.rated === true ? 'rated loop' : 'loop'
    return `Started a ${kind} (${typeof input.count === 'number' ? `${input.count} images` : 'until you stop it'}): ${quoted(input.goal)}`
  },
  learn: ({ input }) => `Learning ${quoted(input.skill, 50)} (target ${str(input.target)}, ${str(input.mode)})`,
  stop_task: ({ output }) => output?.stopped === false ? 'No task was running' : 'Stopped the task',
  // one combination per call: what it tried and how it scored, or the search's end with its winner
  try_loras: ({ output, running, activity }) => {
    const trying = activity.find((item) => item.label.startsWith('Trying '))?.label.replace(/^Trying /, '')
    if (running) return trying ? `Trying ${trying}` : 'Trying LoRAs'
    const tried = output?.tried && typeof output.tried === 'object' && !Array.isArray(output.tried) ? output.tried as Record<string, unknown> : null
    if (output?.winner) return `LoRA search ${str(output.done)}: ${str(output.winner)}`
    if (tried) return `Tried ${str(tried.loras)}: ${tried.inert ? 'does nothing here' : `${str(tried.mean)}/10`}`
    return output?.left_out ? `Left out ${str(output.left_out).split(':')[0]}` : 'Tried LoRAs'
  },
  rate: ({ output, running }) => running ? 'Rating the image…' : 'Rated the image',
  scout_models: ({ input }) => `Asked the model scout: ${quoted(input.task, 60)}`,
  scout_report: () => 'Read the model scout\'s report',
  // the scout's own steps
  search_store: ({ input, output }) => `Searched ${input.source === 'hf' ? 'the Hub' : 'Civitai'}${input.query ? ` for ${quoted(input.query, 40)}` : ''}${Array.isArray(output?.hits) ? ` · ${output.hits.length} found` : ''}`,
  catalog_search: ({ input, output }) => `Searched the models seen before${input.query ? ` for ${quoted(input.query, 40)}` : ''}${typeof output?.total === 'number' ? ` · ${output.total} found` : ''}`,
  survey_models: ({ input, output }) => `Surveyed ${Array.isArray(output?.models) ? output.models.length : str(input.refs).split(/[\s,]+/).filter(Boolean).length} model pages`,
  read_store_page: ({ input, output }) => `Read the page of ${output?.name ? str(output.name) : str(input.ref)}`,
  library_models: ({ input }) => `Listed what is installed${input.query ? ` for ${quoted(input.query, 40)}` : ''}`,
  research_notes: ({ input, output }) => `Read research notes${input.query ? ` on ${quoted(input.query, 40)}` : input.ref ? ` on ${str(input.ref)}` : ''}${Array.isArray(output?.notes) ? ` · ${output.notes.length}` : ''}`,
  note_model: ({ input }) => `Noted ${str(input.ref)}: ${str(input.verdict)}`,
  // the download's own activity names the model and its version ("Downloading qwen-anime Illustration style · v1.0")
  download_model: ({ input, output, running, activity }) => {
    const named = activity.find((item) => item.label.startsWith('Download'))?.label.replace(/^Download(ing|ed) /, '')
    const what = named || str(input.ref)
    return running ? `Downloading ${what}` : output?.ok === false ? `Did not download ${what}` : `Downloaded ${what}`
  },
}


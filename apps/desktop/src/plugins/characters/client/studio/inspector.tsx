import { Check, CircleAlert, Download, ExternalLink, Eye, Trash2, X } from 'lucide-react'
import { useState } from 'react'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { ErrorLine } from '~/components/ui/alert'
import { Tabs } from '~/components/ui/tabs'
import { bytes, dateTime, duration } from '~/lib/format'
import { usePluginHostSelector, usePluginRemembered } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import { CharacterDock } from '../agent/dock'
import { STAGE_LABELS, type Character, type Run, type StageId } from '../../contracts/types'
import { missedWords } from '../../domain/metrics'
import { stageParams } from '../../domain/params'
// registers the design, views and sculpt settings with domain/params (pure: no server code)
import '../../server/gen/params'
import { elapsed, formatNumber, formatParam, groupMetrics, newestFirst, RUN_STATUS_LABELS, runToShow, staleReason } from '../../domain/view'
import { fileUrl } from '../api'
import { DeleteRunDialog } from '../dialogs'
import { characterIdOf, remembered } from '../paths'
import { RunStatusDot } from '../status'
import { useOpenMesh } from './mesh-window'
import { SettingsForm } from './settings-form'
import { useCharacterActions, useCharacterView, useNextParams, useSelectedStage, useViewedRun } from './state'

/** The words of a colour setting left automatic ("From the paint"), shown for its empty value. */
function automaticLabel(stage: StageId, name: string): string | null {
  const spec = stageParams(stage).find((item) => item.name === name)
  return spec?.type === 'color' && spec.automatic ? spec.automatic : null
}

type Tab = 'runs' | 'settings' | 'numbers' | 'checks' | 'files'
const isTab = (value: string): value is Tab => ['runs', 'settings', 'numbers', 'checks', 'files'].includes(value)

/** The studio's right dock: the selected stage's inspector. It follows the character the page in front shows. */
export function CharacterInspector() {
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const id = characterIdOf(pathname)
  return id ? <CharacterDock inspector={<Inspector id={id} />} /> : null
}

function Inspector({ id }: { id: string }) {
  const { character } = useCharacterView(id)
  const [stage] = useSelectedStage(id)
  const [viewed, view] = useViewedRun(id, stage)
  const [stored, rememberTab] = usePluginRemembered(remembered.inspectorTab, 'runs')
  const tab: Tab = isTab(stored) ? stored : 'runs'
  if (!character) return null
  const run = runToShow(character, stage, viewed)
  // the newest run's failure is shown in Checks even while another run is the one shown
  const newest = character.stages[stage].runs.at(-1) ?? null
  const lastFailed = newest?.status === 'failed' && newest.id !== run?.id ? newest : null
  const missed = run ? missedWords(run.gates) : null
  return <div className="flex h-full min-h-0 flex-col">
    <div className="shrink-0 px-3 pt-2">
      <h2 className="font-serif text-ui font-semibold">{STAGE_LABELS[stage]}</h2>
      <p className="truncate text-[10px] text-muted-foreground">{run ? `Showing the run from ${dateTime(run.createdAt)}` : 'No run yet'}</p>
    </div>
    <Tabs ariaLabel="Inspector" variant="underline" value={tab} onChange={rememberTab} className="gap-3 px-3"
      items={[
        { id: 'runs', label: 'Runs', badge: character.stages[stage].runs.length || null },
        { id: 'settings', label: 'Settings' },
        { id: 'numbers', label: 'Numbers', badge: run?.metrics.length || null },
        { id: 'checks', label: 'Checks', badge: run?.gates.length ? missed ?? run.gates.length : null },
        { id: 'files', label: 'Files', badge: run?.files.length || null },
      ]} />
    <div className="min-h-0 flex-1 overflow-y-auto p-3">
      {tab === 'runs' ? <RunsTab character={character} stage={stage} shown={run} view={view} />
        : tab === 'settings' ? <SettingsTab id={id} stage={stage} />
        : tab === 'checks' && (run || lastFailed) ? <div className="space-y-4">
          {lastFailed ? <section>
            <h3 className="mb-1 text-[11px] font-medium text-destructive">The last run failed (stopped by an error) · {dateTime(lastFailed.createdAt)}</h3>
            {lastFailed.error ? <p className="mb-1.5 rounded-md bg-destructive/10 px-2 py-1 text-small text-destructive">{lastFailed.error}</p> : null}
            <ChecksTab run={lastFailed} />
          </section> : null}
          {run ? <section>
            {lastFailed ? <h3 className="mb-1 text-[11px] font-medium text-muted-foreground">The run shown · {dateTime(run.createdAt)}</h3> : null}
            {run.status === 'failed' && run.error ? <p className="mb-1.5 rounded-md bg-destructive/10 px-2 py-1 text-small text-destructive">{run.error}</p> : null}
            <ChecksTab run={run} />
          </section> : null}
        </div>
        : !run ? <p className="text-small text-muted-foreground">Nothing has run on this stage yet.</p>
        : tab === 'numbers' ? <NumbersTab run={run} />
        : tab === 'files' ? <FilesTab character={character} run={run} /> : null}
    </div>
  </div>
}

/** Every run of the stage, newest first: when, by whom, its state and the settings it used; look at it, pick it, delete it. */
function RunsTab({ character, stage, shown, view }: { character: Character; stage: StageId; shown: Run | null; view: (runId: string) => void }) {
  const actions = useCharacterActions(character.id)
  const [deleting, setDeleting] = useState<Run | null>(null)
  const runs = newestFirst(character.stages[stage].runs)
  if (!runs.length) return <p className="text-small text-muted-foreground">Nothing has run on this stage yet. Run it from the stage list, or Run all from the toolbar.</p>
  return <div className="space-y-2">
    {actions.error ? <ErrorLine variant="inline" message={actions.error} onClear={actions.clear} /> : null}
    {runs.map((run) => {
      const picked = character.stages[stage].picked === run.id
      const stale = run.status === 'done' ? staleReason(character, run) : null
      const params = Object.entries(run.params)
      const ms = elapsed(run, Date.now())
      return <article key={run.id} className={cn('rounded-md border p-2', run.id === shown?.id ? 'border-primary/60 bg-primary/5' : 'border-border')}>
        <header className="flex items-center gap-1.5">
          <RunStatusDot status={run.status} />
          <span className="text-small font-medium">{dateTime(run.createdAt)}</span>
          {picked ? <Badge tone="good" title="The stages after this one are made from this run">Picked</Badge> : null}
          {stale ? <Badge tone="warn" title={stale}>Out of date</Badge> : null}
        </header>
        <p className="mt-0.5 text-[10px] text-muted-foreground">
          {run.by === 'bit' ? 'Bit' : 'You'} · {RUN_STATUS_LABELS[run.status]}{ms !== null ? ` · ${duration(ms)}` : ''}
          {Object.keys(run.from).length ? ` · made from ${Object.keys(run.from).map((item) => STAGE_LABELS[item as StageId].toLowerCase()).join(', ')}` : ''}
        </p>
        {run.error ? <p className="mt-1 text-[11px] text-destructive">{run.error}</p> : null}
        {params.length
          ? <dl className="mt-1 grid grid-cols-[auto_1fr] gap-x-2 text-[10px]">
            {params.map(([name, value]) => [<dt key={`${name}:k`} className="text-muted-foreground">{stageParams(stage).find((spec) => spec.name === name)?.label ?? name}</dt>,
              <dd key={`${name}:v`} className="truncate tabular-nums">{value === '' ? automaticLabel(stage, name) ?? formatParam(value) : formatParam(value)}</dd>])}
          </dl>
          : null}
        <div className="mt-1.5 flex flex-wrap gap-1">
          {run.id !== shown?.id ? <Button size="xs" variant="ghost" onClick={() => view(run.id)} title="Show this run in the studio"><Eye className="size-3" />Show</Button> : null}
          {run.status === 'done' && !picked ? <Button size="xs" variant="outline" onClick={() => void actions.pick(stage, run.id).then(() => view(''))} title="The stages after this one will be made from this run"><Check className="size-3" />Pick</Button> : null}
          {run.status === 'running' || run.status === 'queued'
            ? <Button size="xs" variant="ghost" onClick={() => void actions.cancel(run.id)}><X className="size-3" />Stop</Button>
            : <Button size="xs" variant="ghost" onClick={() => setDeleting(run)} className="text-destructive hover:text-destructive"><Trash2 className="size-3" />Delete…</Button>}
        </div>
      </article>
    })}
    {deleting ? <DeleteRunDialog characterId={character.id} stage={stage} runId={deleting.id} label={dateTime(deleting.createdAt)} onClose={() => setDeleting(null)} /> : null}
  </div>
}

/** The settings the next run of the stage takes. */
function SettingsTab({ id, stage }: { id: string; stage: StageId }) {
  const specs = stageParams(stage)
  const [values, setValues] = useNextParams(id, stage)
  if (!specs.length) return <p className="text-small text-muted-foreground">This stage has no settings of its own: it runs from the brief and the stages before it.</p>
  return <div className="space-y-3">
    <p className="text-[10px] text-muted-foreground">For the next run of this stage. Runs already made keep the settings they used (Runs).</p>
    <SettingsForm specs={specs} values={values} onChange={setValues} />
  </div>
}

function NumbersTab({ run }: { run: Run }) {
  const groups = groupMetrics(run.metrics)
  if (!groups.length) return <p className="text-small text-muted-foreground">{run.status === 'done' ? 'This run measured nothing.' : 'The numbers show when the run has measured them.'}</p>
  return <div className="space-y-3">
    {groups.map(({ group, metrics }) => <section key={group}>
      <h3 className="mb-1 text-[11px] font-medium text-muted-foreground">{group}</h3>
      <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-0.5 text-small">
        {metrics.map((metric) => [<dt key={`${metric.id}:k`} className="truncate" title={metric.id}>{metric.label}</dt>,
          <dd key={`${metric.id}:v`} className="text-right tabular-nums">{formatNumber(metric.value)}{metric.unit ? ` ${metric.unit}` : ''}</dd>])}
      </dl>
    </section>)}
  </div>
}

function ChecksTab({ run }: { run: Run }) {
  if (!run.gates.length) return <p className="text-small text-muted-foreground">{run.status === 'done' ? 'This stage has no checks.' : 'The checks show when the run has measured them.'}</p>
  const missed = missedWords(run.gates)
  return <div className="space-y-1.5">
    {missed ? <p className="text-[11px] text-amber-700 dark:text-amber-400">{missed}: they are measurements, shown with their numbers; they did not stop the run.</p> : null}
    <ul className="space-y-1.5">
    {run.gates.map((gate) => <li key={gate.id} className={cn('rounded-md border p-2', gate.ok ? 'border-border' : 'border-amber-500/50 bg-amber-500/5')}>
      <div className="flex items-center gap-1.5">
        {gate.ok ? <Check className="size-3.5 text-emerald-600" /> : <CircleAlert className="size-3.5 text-amber-600" />}
        <span className="min-w-0 flex-1 truncate text-small font-medium">{gate.label}</span>
        <span className="text-[11px] tabular-nums">{formatNumber(gate.value)} {gate.comparison === '<=' ? '≤' : '≥'} {formatNumber(gate.limit)}{gate.unit ? ` ${gate.unit}` : ''}</span>
      </div>
      {gate.hint ? <p className="mt-0.5 text-[10px] text-muted-foreground">{gate.hint}</p> : null}
    </li>)}
    </ul>
  </div>
}

function FilesTab({ character, run }: { character: Character; run: Run }) {
  const openMesh = useOpenMesh()
  if (!run.files.length) return <p className="text-small text-muted-foreground">{run.status === 'done' ? 'This run kept no files.' : 'Its files show as they are made.'}</p>
  return <ul className="space-y-0.5">
    {run.files.map((file) => {
      const url = fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: file.path })
      return <li key={file.path} className="group flex items-center gap-2 rounded px-1 py-0.5 hover:bg-accent/50">
        <span className="min-w-0 flex-1">
          <span className="block truncate text-small" title={file.path}>{file.label || file.path}</span>
          <span className="block truncate text-[10px] text-muted-foreground">{file.path} · {file.role}{file.layer ? ` · ${file.layer}` : ''}</span>
        </span>
        <span className="shrink-0 text-[10px] text-muted-foreground tabular-nums">{bytes(file.bytes)}</span>
        {/* any kept mesh opens by itself in a viewer window: a stage's layers show only one mesh a layer */}
        {file.kind === 'mesh'
          ? <button type="button" title="Look at this mesh" aria-label={`Look at ${file.path}`} className="text-muted-foreground hover:text-foreground"
            onClick={() => openMesh({ url, title: file.label || file.path, subtitle: `${STAGE_LABELS[run.stage]} run · ${file.path}` })}><Eye className="size-3.5" /></button>
          : null}
        <a href={url} target="_blank" rel="noreferrer" title="Open" aria-label={`Open ${file.path}`} className="text-muted-foreground hover:text-foreground"><ExternalLink className="size-3.5" /></a>
        <a href={url} download={file.path.split('/').at(-1)} title="Download" aria-label={`Download ${file.path}`} className="text-muted-foreground hover:text-foreground"><Download className="size-3.5" /></a>
      </li>
    })}
  </ul>
}


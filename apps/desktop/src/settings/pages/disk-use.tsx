import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ChevronRight, LoaderCircle, RefreshCw, Trash2 } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { RemovalDialog } from '~/components/disk-use/removal-dialog'
import { RowList, SizeLine } from '~/components/disk-use/parts'
import { usePluginRuntime } from '~/components/plugins/runtime-context'
import { DeleteWorkspaceDialog } from '~/components/workspaces/delete-workspace'
import { SettingsGroup } from '~/components/settings/settings-layout'
import { ErrorLine } from '~/components/ui/alert'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '~/components/ui/collapsible'
import { LoadingLine } from '~/components/ui/empty-state'
import { diskMeasureQuery, dockerDiskQuery, modelLibraryQuery, startDiskMeasure } from '~/lib/disk-use/api'
import { groupImages, planImageRemoval } from '~/lib/disk-use/plan'
import type { DiskCharacter, DiskReport, DiskWorkspace, ModelLibrarySummary, RemovalItem } from '~/lib/disk-use/types'
import { modelLibraryNavigation } from '~/lib/plugins/capabilities/model-library'
import { dateTime, plural } from '~/lib/format'
import { formatBytes } from '~/lib/utils'
import type { DockerDisk } from '../../../../../infrastructure/conductor/contracts/docker-images'

const Check = ({ checked, disabled, label, onChange }: { checked: boolean; disabled?: boolean; label: string; onChange: (checked: boolean) => void }) =>
  <input type="checkbox" aria-label={label} checked={checked} disabled={disabled} onChange={(event) => onChange(event.target.checked)} className="size-3.5 shrink-0 accent-primary" />

const STATUS: Record<DiskCharacter['status'], { label: string; tone: 'good' | 'warn' | 'muted' }> = {
  finished: { label: 'Finished', tone: 'good' },
  'in-progress': { label: 'In progress', tone: 'warn' },
  unfinished: { label: 'Not finished', tone: 'muted' },
}

function Title({ children }: { children: ReactNode }) { return <div className="px-4 py-2 text-small font-medium uppercase tracking-wide text-muted-foreground">{children}</div> }

export function DiskUsePage() {
  const queryClient = useQueryClient()
  const { runtime, open } = usePluginRuntime()
  const measure = useQuery(diskMeasureQuery)
  const status = measure.data
  const started = status !== undefined && status.state !== 'idle'
  const docker = useQuery({ ...dockerDiskQuery, enabled: started })
  const models = useQuery({ ...modelLibraryQuery, enabled: started })
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set())
  const [removing, setRemoving] = useState<RemovalItem[] | null>(null)
  const [deleting, setDeleting] = useState<DiskWorkspace | null>(null)
  const [starting, setStarting] = useState(false)
  const [startError, setStartError] = useState<string | null>(null)
  const report = status?.state === 'done' ? status.report : null
  const running = status?.state === 'running' || starting

  async function measureAgain() {
    setStarting(true); setStartError(null)
    try {
      queryClient.setQueryData(diskMeasureQuery.queryKey, await startDiskMeasure())
      await Promise.all([queryClient.invalidateQueries({ queryKey: dockerDiskQuery.queryKey }), queryClient.invalidateQueries({ queryKey: modelLibraryQuery.queryKey })])
    } catch (cause) { setStartError(cause instanceof Error ? cause.message : 'The measurement could not start.') } finally { setStarting(false) }
  }
  // opening the page measures once (it is read only and quick); after that only Measure again does
  const opened = useRef(false)
  useEffect(() => {
    if (opened.current || measure.isPending || status?.state !== 'idle') return
    opened.current = true
    void measureAgain()
  }, [measure.isPending, status?.state])
  const toggle = (key: string, on: boolean) => setSelected((current) => { const next = new Set(current); if (on) next.add(key); else next.delete(key); return next })

  // every removable thing the page shows, by selection key
  const items = new Map<string, RemovalItem>()
  const images = docker.data && !docker.data.error ? docker.data.images : []
  const refs = [...selected].filter((key) => key.startsWith('img:')).map((key) => key.slice(4))
  const plan = planImageRemoval(images, refs)
  for (const entry of plan) {
    // the stack's current images (`:local`, or one a running container uses): removing one means a rebuild before it runs again
    const current = images.find((image) => image.tags.includes(entry.ref))?.inUse
    const warning = current ? `${entry.ref} is the image AIStudio runs for this service or engine now. Without it, that service or engine cannot start until it is built again.` : null
    items.set(`img:${entry.ref}`, { key: `img:${entry.ref}`, target: { kind: 'docker-image', ref: entry.ref }, label: entry.ref, detail: entry.kept ?? 'Docker image tag · at least this; layers shared only with other images removed here free too', freed: entry.freed, warning })
  }
  if (docker.data && !docker.data.error) items.set('cache', { key: 'cache', target: { kind: 'build-cache' }, label: 'Docker build cache', detail: `${docker.data.buildCache.entries} entries`, freed: docker.data.buildCache.reclaimable, warning: null })
  for (const workspace of report?.workspaces ?? []) for (const character of workspace.characters) {
    items.set(`char:${workspace.id}:${character.id}`, { key: `char:${workspace.id}:${character.id}`, target: { kind: 'character', workspaceId: workspace.id, id: character.id }, label: character.name, detail: `Character in ${workspace.name} · ${character.path}`, freed: character.bytes, warning: character.warning })
  }
  for (const root of report?.formerRoots ?? []) items.set(`root:${root.path}`, { key: `root:${root.path}`, target: { kind: 'former-root', path: root.path }, label: root.path, detail: `Older storage root · ${root.reason}`, freed: root.bytes, warning: null })
  const chosen = [...selected].map((key) => items.get(key)).filter((item): item is RemovalItem => Boolean(item))
  const chosenFreed = chosen.reduce((sum, item) => sum + item.freed, 0)

  async function openModels() {
    try {
      const library = runtime.host('model-library').capabilities.get(modelLibraryNavigation)
      if (library) await library.open('storage')
      else await open('model-library', '/models')
    } catch { await open('model-library', '/models') }
  }

  return <div className="h-full overflow-y-auto">
    <div className="mx-auto flex w-full max-w-4xl flex-col gap-5 px-6 py-6">
      <div className="flex items-start gap-3">
        <div className="min-w-0">
          <h1 className="font-serif text-heading font-semibold tracking-tight text-foreground">Disk use</h1>
          <p className="mt-0.5 text-ui text-muted-foreground">Where AIStudio's disk space goes. Every size is measured on disk (allocated blocks, a file with several links counted once), never estimated.</p>
        </div>
        <div className="ml-auto flex shrink-0 flex-col items-end gap-1">
          <Button size="sm" disabled={running} onClick={() => void measureAgain()}>{running ? <LoaderCircle className="size-3.5 animate-spin" /> : <RefreshCw className="size-3.5" />}{started ? 'Measure again' : 'Measure'}</Button>
          {report ? <span className="text-small text-muted-foreground" title={`Took ${Math.round(report.durationMs / 100) / 10} s`}>Measured {dateTime(report.measuredAt)}</span> : null}
        </div>
      </div>
      <ErrorLine variant="inline" message={startError ?? measure.error?.message} />
      {status?.state === 'running' ? <p role="status" className="flex items-center gap-2 rounded-md border border-border bg-muted/30 px-3 py-2 text-small text-muted-foreground"><LoaderCircle className="size-3.5 animate-spin" />Measuring… {status.counted.toLocaleString()} items counted. {status.step}</p> : null}
      {status?.state === 'failed' ? <ErrorLine variant="inline" message={status.error} /> : null}
      {!status || status.state === 'idle' ? (measure.isPending ? <LoadingLine what="disk use" /> : <p className="rounded-lg border border-dashed border-border px-4 py-6 text-center text-small text-muted-foreground">Nothing is measured yet. Measuring walks the storage folders, asks Weightroom and Docker, and takes a little while on a big library.</p>) : null}

      {report ? <Overview report={report} models={models.data} docker={docker.data} /> : null}

      {report ? <ReportSections report={report} selected={selected} toggle={toggle} onDelete={setDeleting} /> : null}

      {started ? <SettingsGroup title="Model library" description="Weightroom measures and frees its own models. AIStudio only shows its total.">
        {models.isPending ? <div className="px-4 py-3"><LoadingLine what="the model library size" /></div>
          : models.data?.ok ? <>
            <SizeLine label="Model library" detail={`${models.data.home} · ${plural(models.data.records, 'model')} · measured ${dateTime(Date.parse(models.data.measuredAt))}`} bytes={models.data.total} total={models.data.total} />
            <SizeLine label="Model files" bytes={models.data.models} total={models.data.total} />
            <SizeLine label="Cards, pages, media and index" bytes={models.data.metadata} total={models.data.total} />
            <SizeLine label="Leftovers nothing needs" detail="Partial downloads, inbox files, caches" bytes={models.data.leftovers} total={models.data.total} />
            {models.data.disk ? <div className="px-4 py-2 text-small text-muted-foreground">Its disk: {formatBytes(models.data.disk.free)} free of {formatBytes(models.data.disk.total)}.</div> : null}
          </> : <div className="px-4 py-3"><ErrorLine variant="inline" message={models.data?.error ?? models.error?.message} /></div>}
        <div className="px-4 py-3"><Button size="sm" variant="outline" onClick={() => void openModels()}>Open in Models › Storage</Button></div>
      </SettingsGroup> : null}

      {started ? <DockerSection docker={docker.data} loading={docker.isPending} error={docker.error?.message} selected={selected} toggle={toggle} setSelected={setSelected} /> : null}

      {chosen.length ? <div className="sticky bottom-0 z-10 flex items-center gap-3 rounded-lg border border-border bg-popover px-4 py-3 shadow-lg">
        <span className="text-ui text-foreground">{plural(chosen.length, 'item')} selected · frees {formatBytes(chosenFreed)}</span>
        <Button size="sm" variant="ghost" className="ml-auto" onClick={() => setSelected(new Set())}>Clear</Button>
        <Button size="sm" variant="destructive" onClick={() => setRemoving(chosen)}><Trash2 className="size-3.5" />Remove…</Button>
      </div> : null}
    </div>
    {removing ? <RemovalDialog items={removing} onClose={(removed) => {
      setRemoving(null)
      if (removed.length) { setSelected((current) => new Set([...current].filter((key) => !removed.includes(key)))); void measureAgain() }
    }} /> : null}
    {deleting ? <DeleteWorkspaceDialog open onOpenChange={(next) => { if (!next) setDeleting(null) }} target={{ id: deleting.id, name: deleting.name, paths: { folder: deleting.folder, images: deleting.images, videos: deleting.videos } }} onDeleted={async () => { setDeleting(null); await measureAgain() }} /> : null}
  </div>
}

/** Where the space goes, biggest first: each part's measured total, the detail is in its own section below. */
function Overview({ report, models, docker }: { report: DiskReport; models: ModelLibrarySummary | undefined; docker: DockerDisk | undefined }) {
  const parts: { label: string; detail: string; bytes: number | null }[] = [
    { label: 'Model library', detail: 'Weightroom: models, their pages, and its leftovers', bytes: models?.ok ? models.total : null },
    { label: 'Docker images', detail: "What each of AIStudio's images holds alone; removing several frees more, since layers only they share go too", bytes: docker && !docker.error ? docker.images.reduce((sum, image) => sum + image.uniqueSize, 0) : null },
    { label: 'Docker build cache', detail: docker && !docker.error ? `${formatBytes(docker.buildCache.reclaimable)} of it is unused` : 'Layers kept to make rebuilds fast', bytes: docker && !docker.error ? docker.buildCache.total : null },
    { label: 'Storage root', detail: report.root, bytes: report.rootBytes },
    ...(report.formerRoots.length ? [{ label: 'Older storage roots', detail: report.formerRoots.map((root) => root.path).join(', '), bytes: report.formerRoots.reduce((sum, root) => sum + root.bytes, 0) }] : []),
  ]
  const known = parts.filter((part) => part.bytes !== null) as { label: string; detail: string; bytes: number }[]
  const total = known.reduce((sum, part) => sum + part.bytes, 0)
  const pending = parts.filter((part) => part.bytes === null)
  return <SettingsGroup title="Where the space goes" description={`${formatBytes(total)} in all${pending.length ? ` so far (${pending.map((part) => part.label).join(', ')}: not read yet or unavailable, see below)` : ''}. Biggest first; each part has its own section below.`}>
    {known.sort((a, b) => b.bytes - a.bytes).map((part) => <SizeLine key={part.label} label={part.label} detail={part.detail} bytes={part.bytes} total={total} />)}
  </SettingsGroup>
}

function ReportSections({ report, selected, toggle, onDelete }: { report: DiskReport; selected: ReadonlySet<string>; toggle: (key: string, on: boolean) => void; onDelete: (workspace: DiskWorkspace) => void }) {
  return <>
    <ErrorLine variant="inline" message={report.problems.length ? report.problems.join(' ') : null} />
    {report.unreadable ? <p className="text-small text-muted-foreground">{plural(report.unreadable, 'entry', 'entries')} could not be read and {report.unreadable === 1 ? 'is' : 'are'} not counted.</p> : null}
    <SettingsGroup title="Storage root" description={`${report.root}${report.disk ? ` · ${formatBytes(report.disk.free)} free of ${formatBytes(report.disk.total)} on its disk` : ''}`}>
      <SizeLine label={<span className="font-semibold">Total</span>} bytes={report.rootBytes} total={report.rootBytes} />
      <RowList rows={report.rootRows} total={report.rootBytes} />
      {report.workspacesFolder ? <SizeLine label={report.workspacesFolder.label} detail={report.workspacesFolder.detail} bytes={report.workspacesFolder.bytes} total={report.rootBytes} /> : null}
      <Title>Inside global/</Title>
      <RowList rows={report.globalRows} total={report.rootBytes} empty="Nothing inside." />
      <Title>Inside backups/</Title>
      <RowList rows={report.backupRows} total={report.rootBytes} empty="No backups." />
    </SettingsGroup>

    <SettingsGroup title="Older storage roots" description="Storage folders left from before the root moved. Nothing in the app uses them.">
      {report.formerRoots.length ? report.formerRoots.map((root) => <SizeLine key={root.path} label={root.path} detail={root.reason} bytes={root.bytes} total={Math.max(root.bytes, 1)}
        lead={<Check label={`Select ${root.path}`} checked={selected.has(`root:${root.path}`)} onChange={(on) => toggle(`root:${root.path}`, on)} />} />)
        : <p className="px-4 py-3 text-small text-muted-foreground">None found.</p>}
    </SettingsGroup>

    <SettingsGroup title="Workspaces" description="Each workspace's total and its folders, named by the plugin that owns them. The root total above already includes the ones inside it.">
      {report.workspaces.length ? report.workspaces.map((workspace) => <WorkspaceBlock key={workspace.id} workspace={workspace} selected={selected} toggle={toggle} onDelete={() => onDelete(workspace)} />)
        : <p className="px-4 py-3 text-small text-muted-foreground">No workspaces are registered.</p>}
      {report.unregistered.length ? <>
        <Title>Not in the workspace list</Title>
        <RowList rows={report.unregistered} total={report.rootBytes} />
        <p className="px-4 py-2 text-small text-muted-foreground">These folders sit in the workspaces folder but no registered workspace uses them. Add one from the workspace list, or delete the folder yourself.</p>
      </> : null}
    </SettingsGroup>
  </>
}

function WorkspaceBlock({ workspace, selected, toggle, onDelete }: { workspace: DiskWorkspace; selected: ReadonlySet<string>; toggle: (key: string, on: boolean) => void; onDelete: () => void }) {
  const [open, setOpen] = useState(false)
  const unavailable = workspace.state === 'unavailable'
  return <Collapsible open={open} onOpenChange={setOpen}>
    <div className="flex items-center gap-2 px-4 py-2">
      <CollapsibleTrigger className="flex min-w-0 flex-1 items-center gap-2 text-left" disabled={unavailable}>
        <ChevronRight className={`size-3.5 shrink-0 transition-transform ${open ? 'rotate-90' : ''} ${unavailable ? 'opacity-30' : ''}`} />
        <span className="min-w-0">
          <span className="block truncate text-ui font-medium text-card-foreground">{workspace.name}</span>
          <span className="block truncate text-small text-muted-foreground" title={workspace.folder}>{unavailable ? `Unavailable: ${workspace.problem ?? 'its folder cannot be read'}` : workspace.folder}</span>
        </span>
      </CollapsibleTrigger>
      {unavailable ? <Badge tone="bad">Unavailable</Badge> : <span className="w-20 shrink-0 text-right text-ui tabular-nums text-card-foreground">{formatBytes(workspace.bytes)}</span>}
      <Button size="sm" variant="ghost" title="Delete this workspace with the workspace deletion flow (you type its name)" onClick={onDelete}>Delete workspace…</Button>
    </div>
    <CollapsibleContent>
      <div className="divide-y divide-border border-t border-border bg-muted/20">
        <RowList rows={workspace.rows} total={workspace.bytes} empty="Empty." />
        {workspace.characters.length ? <>
          <Title>Characters</Title>
          {workspace.characters.map((character) => {
            const key = `char:${workspace.id}:${character.id}`
            const badge = STATUS[character.status]
            return <SizeLine key={key} label={character.name} detail={character.blocked ?? character.folder} title={character.path} bytes={character.bytes} total={workspace.bytes}
              lead={<Check label={`Select ${character.name}`} checked={selected.has(key)} disabled={Boolean(character.blocked)} onChange={(on) => toggle(key, on)} />}
              trail={<Badge tone={badge.tone}>{badge.label}</Badge>} />
          })}
        </> : null}
      </div>
    </CollapsibleContent>
  </Collapsible>
}

function DockerSection({ docker, loading, error, selected, toggle, setSelected }: { docker: DockerDisk | undefined; loading: boolean; error?: string; selected: ReadonlySet<string>; toggle: (key: string, on: boolean) => void; setSelected: (next: ReadonlySet<string>) => void }) {
  if (loading) return <SettingsGroup title="Docker" description="Images, build cache and volumes the AIStudio stack made."><div className="px-4 py-3"><LoadingLine what="Docker disk use" /></div></SettingsGroup>
  if (!docker || docker.error) return <SettingsGroup title="Docker" description="Images, build cache and volumes the AIStudio stack made."><div className="px-4 py-3"><ErrorLine variant="inline" message={docker?.error ? `Docker could not be read: ${docker.error}` : error} /></div></SettingsGroup>
  const groups = groupImages(docker.images)
  const imageBytes = groups.reduce((sum, group) => sum + group.total, 0)
  const free = (key: string) => { const next = new Set(selected); next.delete(key); return next }
  return <SettingsGroup title="Docker" description={`Measured ${dateTime(Date.parse(docker.measuredAt))}. Only AIStudio's own tagged images are listed; removing a tag frees nothing while another tag names the same image.`}>
    <SizeLine label={<span className="font-semibold">Images</span>} detail={`${plural(groups.length, 'repository', 'repositories')} · each image's own layers; layers several images share (rollback tags of one service) free only when all of them go, and a removal reports what it really freed`} bytes={imageBytes} total={Math.max(imageBytes, 1)} />
    {groups.map((group) => <Collapsible key={group.repository}>
      <CollapsibleTrigger className="group flex w-full items-center gap-2 border-t border-border px-4 py-2 text-left">
        <ChevronRight className="size-3.5 shrink-0 transition-transform group-data-[state=open]:rotate-90" />
        <span className="min-w-0 flex-1 truncate text-ui text-card-foreground">{group.repository}</span>
        <span className="text-small text-muted-foreground">{plural(group.tagCount, 'tag')}</span>
        <span className="w-20 text-right text-ui tabular-nums">{formatBytes(group.total)}</span>
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="divide-y divide-border border-t border-border bg-muted/20">
          {group.tagCount > 1 ? <div className="flex gap-2 px-4 py-2">
            <Button size="sm" variant="outline" onClick={() => {
              const next = new Set(selected)
              // the old builds and rollback tags: never the image the stack runs now (`:local`, or one a container runs)
              group.images.forEach((row) => { if (!row.image.blocked && !row.image.inUse) for (const tag of row.tags) next.add(`img:${tag.ref}`) })
              setSelected(next)
            }}>Select the ones not in use</Button>
          </div> : null}
          {group.images.map((row) => <div key={row.image.id}>
            {row.tags.map((tag) => <SizeLine key={tag.ref} label={tag.tag}
              detail={[`created ${dateTime(Date.parse(row.image.createdAt))}`, `frees at least ${formatBytes(row.image.uniqueSize)} alone (${formatBytes(row.image.size)} with shared layers)`, row.image.tags.length > 1 ? `${row.image.tags.length} tags on this image` : null,
                row.image.containers.length ? `used by ${row.image.containers.map((c) => c.name + (c.running ? ' (running)' : '')).join(', ')}` : null, row.image.blocked].filter(Boolean).join(' · ')}
              bytes={row.image.uniqueSize} total={Math.max(group.total, 1)} title={tag.ref}
              lead={<Check label={`Select ${tag.ref}`} checked={selected.has(`img:${tag.ref}`)} disabled={Boolean(row.image.blocked)} onChange={(on) => on ? toggle(`img:${tag.ref}`, true) : setSelected(free(`img:${tag.ref}`))} />}
              trail={row.image.blocked ? <Badge tone="warn">In use</Badge> : undefined} />)}
          </div>)}
        </div>
      </CollapsibleContent>
    </Collapsible>)}
    <Title>Build cache</Title>
    <SizeLine label="Build cache" detail={`${plural(docker.buildCache.entries, 'entry', 'entries')} · ${formatBytes(docker.buildCache.total)} in all, ${formatBytes(docker.buildCache.reclaimable)} can be removed`} bytes={docker.buildCache.reclaimable} total={Math.max(docker.buildCache.total, 1)}
      lead={<Check label="Select the build cache" checked={selected.has('cache')} disabled={docker.buildCache.reclaimable === 0} onChange={(on) => toggle('cache', on)} />} />
    <Title>Volumes</Title>
    {docker.volumes.length ? docker.volumes.map((volume) => <SizeLine key={volume.name} label={volume.name} detail={`${plural(volume.containers, 'container')}: sizes only, never removed from here`} bytes={volume.size} total={Math.max(...docker.volumes.map((item) => item.size), 1)} />)
      : <p className="px-4 py-3 text-small text-muted-foreground">No volumes.</p>}
  </SettingsGroup>
}

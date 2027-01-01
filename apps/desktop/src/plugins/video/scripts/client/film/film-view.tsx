import { Clapperboard, LoaderCircle, Maximize2, Trash2, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { SyncedPlayers } from '~/components/studio-kit/synced-players'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { NumberBox } from '~/components/ui/number-input'
import { Progress } from '~/components/ui/progress'
import { Select } from '~/components/ui/select'
import { cn } from '~/lib/utils'
import type { FilmJoin, FilmRecipe, FilmSettings, ScriptsItem, ScriptsSession } from '../../contracts/types'
import { ItemThumb } from '../kit/item-thumb'
import { useOpenItem } from '../kit/item-viewer'
import { itemFileUrl, itemSideSrc, jobPercent } from '../kit/media'
import { useJob, useScripts } from '../state/hooks'

/** What the script stitches with until the user chooses (the same defaults the server uses). */
const DEFAULT_FILM: FilmSettings = { within: 'cut', between: 'dissolve', overlapFrames: 12 }
const MIN_OVERLAP = 6
const MAX_OVERLAP = 48

const live = (item: ScriptsItem) => item.state === 'queued' || item.state === 'running'

/** The recipe of a film item, or null when it kept none. */
const recipeOf = (film: ScriptsItem): FilmRecipe | null => film.recipe?.kind === 'film' && Array.isArray(film.recipe.takes) ? film.recipe as unknown as FilmRecipe : null

/** The shots in story order with their numbers and chosen ready take (null: none yet). */
function storyTakes(session: ScriptsSession, items: readonly ScriptsItem[]): { id: string; number: number; take: ScriptsItem | null }[] {
  const byId = new Map(items.map((item) => [item.id, item]))
  const out: { id: string; number: number; take: ScriptsItem | null }[] = []
  for (const scene of session.scenes) {
    for (const shot of session.shots) {
      if (shot.scene !== scene.id) continue
      const take = shot.chosenTake ? byId.get(shot.chosenTake) ?? null : null
      out.push({ id: shot.id, number: out.length + 1, take: take && take.state === 'ready' && take.media?.type === 'video' ? take : null })
    }
  }
  return out
}

/** True when the shots' chosen takes are not the ones the film was made from (a take changed, a shot was added, removed or lost its take). */
function outOfDate(film: ScriptsItem, story: ReturnType<typeof storyTakes>): boolean {
  const recipe = recipeOf(film)
  if (!recipe) return false
  const now = story.flatMap(({ id, take }) => take ? [`${id}:${take.id}:${take.rev}`] : [])
  const then = recipe.takes.map((take) => `${take.shot}:${take.item}:${take.rev}`)
  return now.length !== then.length || now.some((entry, at) => entry !== then[at])
}

/** "Shots 3 and 5", "Shot 2", "Shots 1, 2 and 4". */
function shotList(numbers: number[]): string {
  const head = numbers.slice(0, -1).join(', ')
  return `${numbers.length === 1 ? 'Shot' : 'Shots'} ${numbers.length === 1 ? numbers[0] : `${head} and ${numbers[numbers.length - 1]}`}`
}

const lengthOf = (seconds: number) => seconds >= 60 ? `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s` : `${seconds.toFixed(1)} s`
const dateOf = (at: number) => new Date(at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })

/** The film in front: a player once it is ready, the real progress while it is made, the reason when it failed. */
function BigFilm({ film, menu }: { film: ScriptsItem; menu: ContextMenuItem[] }) {
  const { sessionId } = useScripts()
  const job = useJob(live(film) ? film.id : null)
  const percent = jobPercent(job)
  if (film.state === 'ready' && film.media?.type === 'video') {
    return <ContextMenu items={menu}>
      <div className="aspect-video w-full overflow-hidden rounded-md bg-black">
        <SyncedPlayers layout="one" keys sources={[{
          id: film.id, url: itemFileUrl(sessionId, film), label: film.label, poster: itemSideSrc(sessionId, film, 'poster.jpg'),
          frames: film.media.frames ?? null, fps: film.media.fps,
        }]} />
      </div>
    </ContextMenu>
  }
  return <ContextMenu items={menu}>
    <div className="flex aspect-video w-full flex-col items-center justify-center gap-2 rounded-md bg-muted/40 p-3 text-center text-small text-muted-foreground">
      {live(film)
        ? <div className="w-2/3 space-y-1">
          <p>{job?.stage ?? (film.state === 'queued' ? 'Starting' : 'Stitching the film')}{percent !== null ? ` ${percent}%` : ''}</p>
          <Progress fraction={percent === null ? null : percent / 100} size="sm" label="Stitching progress" />
        </div>
        : <p className={cn(film.state === 'failed' && 'text-destructive')}>{film.state === 'failed' ? film.error ?? 'The film failed.' : 'This film was stopped.'}</p>}
    </div>
  </ContextMenu>
}

/** One earlier film in the strip. */
function FilmTile({ film, selected, menu, onSelect, onView }: { film: ScriptsItem; selected: boolean; menu: ContextMenuItem[]; onSelect: (id: string) => void; onView: (id: string) => void }) {
  return <ContextMenu items={menu}>
    <button type="button" aria-pressed={selected} aria-label={`Film: ${film.label}`} onClick={() => { onSelect(film.id); if (film.state === 'ready') onView(film.id) }}
      className={cn('flex w-36 shrink-0 flex-col gap-1 rounded-md border bg-card p-1 text-left', selected ? 'border-primary ring-1 ring-primary' : 'border-border/60 hover:bg-accent/50')}>
      <div className="aspect-video w-full overflow-hidden rounded"><ItemThumb item={film} thumb className="size-full" /></div>
      <div className="flex min-h-5 flex-wrap items-center gap-1 text-small text-muted-foreground">
        {film.state === 'failed' ? <Badge tone="bad">Failed</Badge> : null}
        {film.state === 'cancelled' ? <Badge>Stopped</Badge> : null}
        {live(film) ? <Badge tone="accent" icon={LoaderCircle}>Stitching</Badge> : null}
        {film.state === 'ready' ? dateOf(film.createdAt) : null}
      </div>
    </button>
  </ContextMenu>
}

/** The Film view: how the takes are joined, the newest film large, the earlier ones in a strip. */
export function FilmView() {
  const { session, items, actions } = useScripts()
  const [picked, setPicked] = useState<string | null>(null)
  const openItem = useOpenItem()
  const films = useMemo(() => items.filter((item) => item.kind === 'film').sort((a, b) => b.createdAt - a.createdAt), [items])
  const story = useMemo(() => session ? storyTakes(session, items) : [], [session, items])
  if (!session) return null
  const settings = { ...DEFAULT_FILM, ...session.settings?.film }
  const setFilm = (patch: Partial<FilmSettings>) => void actions.change({ type: 'settings', patch: { film: { ...settings, ...patch } } })
  const withTake = story.filter((shot) => shot.take).length
  const left = story.filter((shot) => !shot.take).map((shot) => shot.number)
  const selected = films.find((film) => film.id === picked) ?? films[0] ?? null
  const making = films.some(live)
  const readyIds = films.filter((film) => film.state === 'ready').map((film) => film.id)
  const view = (id: string) => openItem(id, readyIds)
  const newest = films[0] ?? null
  const menuOf = (film: ScriptsItem): ContextMenuItem[] => [
    live(film)
      ? { label: 'Stop', icon: X, onSelect: () => void actions.cancel(film.id) }
      : { label: 'Remove', icon: Trash2, destructive: true, onSelect: () => void actions.removeItem(film.id) },
  ]
  const reason = withTake === 0 ? 'No shot has a take yet: make and choose a take first.' : making ? 'A film is being made.' : null
  const joinSelect = (label: string, value: FilmJoin, options: { value: FilmJoin; label: string }[], onChange: (join: FilmJoin) => void) =>
    <label className="flex min-w-40 flex-col gap-1 text-small text-muted-foreground">
      {label}
      <Select aria-label={label} value={value} containerClassName="w-44" onChange={(event) => onChange(event.target.value as FilmJoin)}>
        {options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
      </Select>
    </label>

  return <section aria-label="Film" className="mx-auto w-full max-w-4xl space-y-4 p-4">
    <div className="flex flex-wrap items-end gap-3">
      {joinSelect('Inside a scene', settings.within, [{ value: 'cut', label: 'Cut' }, { value: 'dissolve', label: 'Dissolve' }], (within) => setFilm({ within }))}
      {joinSelect('Between scenes', settings.between, [{ value: 'cut', label: 'Cut' }, { value: 'dissolve', label: 'Dissolve' }, { value: 'dip', label: 'Dip to black' }], (between) => setFilm({ between }))}
      <label className="flex flex-col gap-1 text-small text-muted-foreground">
        Length
        <NumberBox value={settings.overlapFrames} min={MIN_OVERLAP} max={MAX_OVERLAP} step={1} integer unit="frames" ariaLabel="Length of a dissolve or dip in frames" onCommit={(overlapFrames) => setFilm({ overlapFrames })} />
      </label>
      <Button disabled={reason !== null} title={reason ?? undefined} onClick={() => void actions.stitch()} className="ml-auto">
        <Clapperboard className="size-4" />Stitch the film
      </Button>
    </div>
    {reason && !making ? <p className="text-small text-muted-foreground">{reason}</p> : null}
    {left.length && withTake ? <p className="text-small text-muted-foreground">{shotList(left)} {left.length === 1 ? 'has' : 'have'} no take yet and {left.length === 1 ? 'is' : 'are'} left out.</p> : null}

    {selected
      ? <div className="space-y-2">
        <BigFilm film={selected} menu={menuOf(selected)} />
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-small text-muted-foreground">
          <span>{dateOf(selected.createdAt)}</span>
          {recipeOf(selected) ? <span>{recipeOf(selected)!.takes.length} {recipeOf(selected)!.takes.length === 1 ? 'shot' : 'shots'}</span> : null}
          {selected.media?.seconds ? <span>{lengthOf(selected.media.seconds)}</span> : null}
          {selected.state === 'ready' ? <Button variant="outline" size="sm" onClick={() => view(selected.id)}><Maximize2 className="size-3.5" />View large</Button> : null}
          {live(selected) ? <Button variant="outline" size="sm" onClick={() => void actions.cancel(selected.id)}><X className="size-3.5" />Stop</Button> : null}
          {!live(selected) ? <Button variant="outline" size="sm" onClick={() => void actions.removeItem(selected.id)}><Trash2 className="size-3.5" />Remove</Button> : null}
        </div>
        {newest && selected.id === newest.id && newest.state === 'ready' && outOfDate(newest, story)
          ? <p className="text-small text-amber-700 dark:text-amber-400">The script changed since this film: stitch it again.</p>
          : null}
      </div>
      : <div className="flex aspect-video w-full items-center justify-center rounded-md border border-dashed border-border px-3 text-center text-small text-muted-foreground">
        No film yet. Once the shots have their takes, stitch them here to watch the whole video.
      </div>}

    {films.length > 1
      ? <div className="flex gap-2 overflow-x-auto pb-1" aria-label="Earlier films">
        {films.map((film) => <FilmTile key={film.id} film={film} selected={film.id === selected?.id} menu={menuOf(film)} onSelect={setPicked} onView={view} />)}
      </div>
      : null}
  </section>
}

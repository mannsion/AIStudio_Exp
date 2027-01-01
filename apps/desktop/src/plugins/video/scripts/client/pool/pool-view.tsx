import { Check, Eye, Film, Trash2 } from 'lucide-react'
import { memo, useMemo, useState } from 'react'
import { Badge } from '~/components/ui/badge'
import { ContextMenu, type ContextMenuItem } from '~/components/ui/context-menu'
import { cn } from '~/lib/utils'
import type { ItemKind, ScriptsItem } from '../../contracts/types'
import { isStale } from '../../domain/derive'
import { ItemThumb } from '../kit/item-thumb'
import { useOpenItem } from '../kit/item-viewer'
import { lookLabel } from '../kit/looks'
import { itemFileUrl } from '../kit/media'
import { useOpenShot, useRemembered, useRunning, useScripts } from '../state/hooks'


/**
 * The newest verdict on a take or frame: nothing when it was never checked; "N people" when the rules counted them and they fit,
 * "Note" when the count came out short (a small or dark figure is easily missed, so nothing was made again), "Problem" when not.
 * The numbers and the words are in its tooltip. Every composed frame and every take's end is counted, whether or not the script checks its work.
 */
export function CheckBadge({ item }: { item: ScriptsItem }) {
  const check = item.check
  if (!check) return null
  const signals = check.signals
  const expected = signals ? (signals.expected.min === signals.expected.max ? `${signals.expected.max} expected` : `${signals.expected.min} to ${signals.expected.max} expected`) : null
  const found = signals?.people.length ? `${[...new Set(signals.people)].join(' or ')} found` : null
  const lines = [check.by === 'rules' ? 'The rules counted the people' : check.by === 'user' ? 'You checked it' : 'Bit looked at it', [expected, found].filter(Boolean).join(', '), ...(check.problems ?? [])].filter(Boolean)
  const title = lines.join('\n')
  if (!check.ok) return <Badge tone="bad" title={title}>Problem</Badge>
  if (check.problems?.length) return <Badge tone="muted" title={title}>Note</Badge>
  const counted = check.by === 'rules' && signals?.people.length ? `${signals.people.at(-1)} ${signals.people.at(-1) === 1 ? 'person' : 'people'}` : 'Checked'
  return <Badge tone="good" title={title}>{counted}</Badge>
}

type Filter = 'all' | 'take' | 'film' | 'frame' | 'drawing' | 'upload' | 'failed'

const FILTERS: { id: Filter; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'take', label: 'Takes' },
  { id: 'film', label: 'Films' },
  { id: 'frame', label: 'Scene drawings' },
  { id: 'drawing', label: 'Drawings' },
  { id: 'upload', label: 'Uploads' },
  { id: 'failed', label: 'Failed' },
]

const KIND_LABEL: Record<ItemKind, string> = { take: 'Take', film: 'Film', frame: 'Scene drawing', drawing: 'Drawing', upload: 'Upload' }

const live = (item: ScriptsItem) => item.state === 'queued' || item.state === 'running'
const isVideo = (item: ScriptsItem) => item.state === 'ready' && item.media?.type === 'video'
const matches = (item: ScriptsItem, filter: Filter) => filter === 'all' ? true : filter === 'failed' ? item.state === 'failed' : item.kind === filter
const dateOf = (at: number) => new Date(at).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })

type CardProps = { item: ScriptsItem; label: string; look: boolean; number: number | null; chosen: boolean; stale: boolean; menu: ContextMenuItem[]; onOpen: () => void }

const Card = memo(function Card({ item, label, look, number, chosen, stale, menu, onOpen }: CardProps) {
  const { sessionId } = useScripts()
  const running = useRunning()
  const [hover, setHover] = useState(false)
  const busy = live(item) || running(item.id)
  return <ContextMenu items={menu}>
    <div className="flex min-w-0 flex-col gap-1 rounded-md border border-border/60 bg-card p-1.5">
      <div className="relative" onMouseEnter={() => setHover(true)} onMouseLeave={() => setHover(false)}>
        <ItemThumb item={item} onOpen={onOpen} />
        {hover && isVideo(item) && !busy
          ? <video src={itemFileUrl(sessionId, item)} muted loop autoPlay playsInline className="pointer-events-none absolute inset-0 size-full rounded-md bg-black object-contain" />
          : null}
      </div>
      <p className="truncate px-0.5 text-small font-medium" title={label}>{label}</p>
      <div className="flex min-h-5 flex-wrap items-center gap-1 px-0.5">
        <Badge>{look ? 'Look' : KIND_LABEL[item.kind] ?? item.kind}</Badge>
        {chosen ? <Badge tone="good" icon={Check}>Chosen</Badge> : null}
        {item.state === 'queued' ? <Badge tone="accent">Queued</Badge> : busy ? <Badge tone="accent">Running</Badge> : null}
        {item.state === 'failed' ? <Badge tone="bad" title={item.error ?? undefined}>Failed</Badge> : null}
        {stale && item.state === 'ready' ? <Badge tone="warn" title="Made from older inputs">Out of date</Badge> : null}
        <CheckBadge item={item} />
        <span className="ml-auto flex items-center gap-1.5 text-[11px] text-muted-foreground tabular-nums">
          {number !== null ? <span>Shot {number}</span> : null}
          <span>{dateOf(item.createdAt)}</span>
        </span>
      </div>
    </div>
  </ContextMenu>
})

function Grid({ children }: { children: React.ReactNode }) {
  return <div className="grid gap-2.5" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))' }}>{children}</div>
}

/** Everything made for the script in one place, newest first: takes, films, scene drawings, drawings and uploads. */
export function PoolView() {
  const { session, items, derived, actions } = useScripts()
  const open = useOpenItem()
  const openShot = useOpenShot()
  const [stored, setFilter] = useRemembered<Filter>('made.filter', 'all')
  const filter: Filter = FILTERS.some((one) => one.id === stored) ? stored : 'all'
  const [byShot, setByShot] = useRemembered<boolean>('made.byShot', false)

  const listed = useMemo(() => items.filter((item) => matches(item, filter)).sort((a, b) => b.createdAt - a.createdAt), [items, filter])
  const groups = useMemo(() => {
    if (!byShot) return null
    const out: { id: string; title: string; items: ScriptsItem[] }[] = []
    for (const [id, d] of derived) {
      const own = listed.filter((item) => (item.kind === 'take' || item.kind === 'frame') && item.for?.shot === id)
      if (own.length) out.push({ id, title: `Shot ${d.number} — ${d.shot.name}`, items: own })
    }
    const rest = listed.filter((item) => !((item.kind === 'take' || item.kind === 'frame') && item.for?.shot && derived.has(item.for.shot)))
    if (rest.length) out.push({ id: '', title: 'Other', items: rest })
    return out
  }, [byShot, derived, listed])
  const order = useMemo(() => (groups ? groups.flatMap((group) => group.items) : listed).map((item) => item.id), [groups, listed])

  const card = (item: ScriptsItem) => {
    const shotId = item.for?.shot ?? null
    const d = shotId ? derived.get(shotId) ?? null : null
    const chosen = item.kind === 'take' && d?.shot.chosenTake === item.id
    const menu: ContextMenuItem[] = [
      { label: 'View large', icon: Eye, onSelect: () => open(item.id, order) },
      ...(item.kind === 'take' && item.state === 'ready' && !chosen && shotId ? [{ label: 'Use this take', icon: Check, onSelect: () => void actions.change({ type: 'shot.choose', id: shotId, take: item.id }) }] : []),
      ...(d && shotId ? [{ label: 'Open shot', icon: Film, onSelect: () => openShot(shotId) }] : []),
      null,
      { label: 'Remove', icon: Trash2, destructive: true, onSelect: () => void actions.removeItem(item.id) },
    ]
    const look = session ? lookLabel(session, item) : null
    return <Card key={item.id} item={item} label={look ?? item.label} look={look !== null} number={d?.number ?? null} chosen={chosen} stale={d ? isStale(item, d) : false} menu={menu} onOpen={() => open(item.id, order)} />
  }

  return <div className="flex h-full min-h-0 flex-col">
    <div className="flex flex-wrap items-center gap-1.5 border-b border-border px-4 py-2" role="toolbar" aria-label="Filter what was made">
      {FILTERS.map(({ id, label }) => <button key={id} type="button" aria-pressed={filter === id} onClick={() => setFilter(id)}
        className={cn('rounded-full border px-2.5 py-0.5 text-small', filter === id ? 'border-primary bg-primary/10 text-foreground' : 'border-border text-muted-foreground hover:bg-accent/50')}>{label}</button>)}
      <button type="button" aria-pressed={byShot} onClick={() => setByShot(!byShot)}
        className={cn('ml-auto rounded-full border px-2.5 py-0.5 text-small', byShot ? 'border-primary bg-primary/10 text-foreground' : 'border-border text-muted-foreground hover:bg-accent/50')}>By shot</button>
    </div>
    <div className="min-h-0 flex-1 overflow-y-auto p-4">
      {!listed.length
        ? <p className="py-10 text-center text-small text-muted-foreground">{filter === 'all' ? 'Nothing has been made for this script yet.' : 'Nothing matches this filter.'}</p>
        : groups
          ? <div className="space-y-5">{groups.map((group) => <section key={group.id || 'other'} aria-label={group.title} className="space-y-2">
            <h3 className="text-small font-semibold">{group.title}</h3>
            <Grid>{group.items.map(card)}</Grid>
          </section>)}</div>
          : <Grid>{listed.map(card)}</Grid>}
    </div>
  </div>
}

import { useQuery } from '@tanstack/react-query'
import { AudioLines, Clapperboard, Film, ImageIcon, Plus, Wand2 } from 'lucide-react'
import { useCallback, useMemo, useState } from 'react'
import { ItemCard } from '~/components/library/item-card'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { ago, errorMessage, plural } from '~/lib/format'
import { PluginLink } from '~/lib/plugins/host/context'
import type { ScratchSummary } from '~/plugins/video/scratch/contracts/types'
import { scratchListQuery, scratchMediaSrc, scratchTakeSrc } from '../api'
import { DeleteScratchDialog, NewScratchDialog } from '../workspace/dialogs'
import { scratchPage } from '~/plugins/video/contracts/paths'

const coverSrc = (item: ScratchSummary) => item.cover ? 'take' in item.cover ? scratchTakeSrc(item.id, item.cover.take, 'poster') : scratchMediaSrc(item.id, item.cover.media, { thumb: true }) : null

const CAN_DO = [
  { icon: Wand2, text: 'Words alone, with sound' }, { icon: ImageIcon, text: 'First and last frames, guides' }, { icon: Film, text: 'Continue a clip' },
  { icon: Clapperboard, text: 'Reference pictures, videos, voices' }, { icon: AudioLines, text: 'Audio at a time, lip-sync' },
] as const

/** A recent take: its poster, playing muted while the pointer rests on it. */
function RecentTake({ item }: { item: ScratchSummary }) {
  const [hover, setHover] = useState(false)
  if (!item.cover || !('take' in item.cover)) return null
  return <PluginLink href={scratchPage(item.id)} onMouseEnter={() => setHover(true)} onMouseLeave={() => setHover(false)} onFocus={() => setHover(true)} onBlur={() => setHover(false)} title={`${item.name}: open it`}
    className="group relative block h-24 shrink-0 overflow-hidden rounded-lg border border-border bg-black outline-none focus-visible:ring-2 focus-visible:ring-ring/60" style={{ aspectRatio: '16 / 9' }}>
    <img src={scratchTakeSrc(item.id, item.cover.take, 'poster')} alt="" loading="lazy" draggable={false} className="size-full object-cover" />
    {hover ? <video src={scratchTakeSrc(item.id, item.cover.take, 'clip')} muted loop autoPlay playsInline preload="none" className="absolute inset-0 size-full object-cover" /> : null}
    <span className="absolute inset-x-0 bottom-0 truncate bg-gradient-to-t from-black/80 to-transparent px-1.5 pt-3 pb-0.5 text-[10px] text-white">{item.name}</span>
  </PluginLink>
}

/** /video/scratch: the scratch sessions as cards, a strip of recent takes, and a way to start a new one. */
export function ScratchHome() {
  const list = useQuery(scratchListQuery())
  const [creating, setCreating] = useState(false)
  const [doomed, setDoomed] = useState<string | null>(null)
  const sessions = useMemo(() => [...(list.data ?? [])].filter((item) => item.kind !== 'test').sort((a, b) => b.updatedAt - a.updatedAt), [list.data])
  const recent = useMemo(() => sessions.filter((item) => item.cover && 'take' in item.cover).slice(0, 12), [sessions])
  const create = useCallback(() => setCreating(true), [])
  const refetch = list.refetch
  const retry = useCallback(() => { void refetch() }, [refetch])
  return <>
    <LibraryPage title="Scratch" intro="Make any MiniMax H3 clip, one take at a time, with Bit working beside you."
      actions={<Button onClick={create}><Plus className="size-4" />New scratch</Button>}
      toolbar={<ul className="flex flex-wrap gap-1.5">
        {CAN_DO.map(({ icon: Icon, text }) => <li key={text} className="flex items-center gap-1.5 rounded-full border border-border bg-muted/40 px-2.5 py-1 text-small text-muted-foreground"><Icon className="size-3.5 text-primary" />{text}</li>)}
      </ul>}
      error={list.error ? errorMessage(list.error) : null} onRetry={retry} loading={list.isPending && 'scratches'}
      empty={sessions.length ? undefined : <EmptyState icon={Clapperboard} title="No scratches yet."
        action={<Button onClick={create}><Plus className="size-4" />New scratch</Button>}>
        Start one, write a line or drop a picture on a frame, and press Ctrl+Enter. Or ask Bit to do it while you watch.
      </EmptyState>}>
      {recent.length
        ? <section className="space-y-2">
          <h2 className="text-small font-semibold tracking-wide text-muted-foreground uppercase">Recent takes</h2>
          <div className="flex gap-2 overflow-x-auto pb-1">{recent.map((item) => <RecentTake key={item.id} item={item} />)}</div>
        </section>
        : null}
      <section className="space-y-2">
        <h2 className="text-small font-semibold tracking-wide text-muted-foreground uppercase">Scratches</h2>
        <LibraryGrid min="15rem">
          {sessions.map((item) => <ItemCard key={item.id} id={item.id} href={scratchPage(item.id)} cover={coverSrc(item)} fallbackIcon={Clapperboard} aspect="16/9"
            title={item.name} coverBadge={plural(item.takes, 'take')} meta={ago(item.updatedAt)} onDelete={setDoomed} deleteLabel="Delete this scratch" />)}
        </LibraryGrid>
      </section>
    </LibraryPage>
    {creating ? <NewScratchDialog open onOpenChange={setCreating} /> : null}
    <DeleteScratchDialog sessionId={doomed} onClose={() => setDoomed(null)} />
  </>
}

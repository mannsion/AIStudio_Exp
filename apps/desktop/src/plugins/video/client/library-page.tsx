import { useQuery } from '@tanstack/react-query'
import { Check, Copy, Download, Film, Library, Play } from 'lucide-react'
import { memo, useMemo, useState } from 'react'
import { LibraryGrid, LibraryPage as LibraryFrame } from '~/components/library/library-page'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Select } from '~/components/ui/select'
import { dateTime, errorMessage } from '~/lib/format'
import { PluginLink, usePluginHost, usePluginRemembered } from '~/lib/plugins/host/context'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import { H3_FPS } from '~/lib/video/h3'
import { scratchPage, scriptsPage } from '../contracts/paths'
import { type ScratchLibraryItem, scratchLibraryQuery, scratchMediaSrc, scratchTakeSrc } from '../scratch/client/api'
import { openTakeViewer } from '../scratch/client/takes/take-viewer'
import { type ScriptsLibraryItem, scriptsLibraryQuery } from '../scripts/client/library-api'
import { itemFileUrl, itemSideSrc } from '../scripts/client/kit/media'

/** A video as the library shows it, from either place: a row's chosen take or a stitched string (Scratch), a shot's take (Scripts). */
type Card = {
  key: string
  /** Where it was made: `scratch:<id>` or `scripts:<id>` (what the first filter picks). */
  from: string
  /** The scratch's or script's name. */
  owner: string
  kind: 'take' | 'stitch'
  /** What it is, on its pill: "row 2 · take 5", "stitched", "shot 3 · take". */
  what: string
  facts: string
  createdAt: number
  /** A picture to show (a take's poster), else an icon. */
  poster: string | null
  download: string
  path: string
  /** The scratch or script it belongs to. */
  href: string
  play: (host: PluginHost) => void
}

/** A length as "0:05". */
const lengthText = (ms: number) => {
  const total = Math.round(ms / 1000)
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}

/** Facts joined as the cards show them: "1344×768 · 24 fps · 0:05 · Oct 14, 2026, 9:30 PM". */
const factsOf = (...facts: (string | null)[]) => facts.filter(Boolean).join(' · ')

const scratchCard = (item: ScratchLibraryItem): Card => {
  const common = {
    from: `scratch:${item.sessionId}`, owner: item.sessionName, createdAt: item.createdAt, path: item.path, href: scratchPage(item.sessionId),
    facts: factsOf(item.width && item.height ? `${item.width}×${item.height}` : null, `${H3_FPS} fps`, item.seconds ? lengthText(item.seconds * 1000) : null, dateTime(item.createdAt)),
  }
  if (item.kind === 'take') {
    return {
      ...common, key: `scratch-take:${item.id}`, kind: 'take', what: `row ${item.row} · take ${item.number}`,
      poster: item.poster ? scratchTakeSrc(item.sessionId, item.id, 'poster', { version: item.version ?? undefined }) : null,
      download: scratchTakeSrc(item.sessionId, item.id, 'clip', { download: true }),
      play: (host) => openTakeViewer(host, { kind: 'take', sessionId: item.sessionId, takeId: item.id }),
    }
  }
  return {
    ...common, key: `scratch-stitch:${item.id}`, kind: 'stitch', what: 'stitched',
    poster: scratchMediaSrc(item.sessionId, item.id, { thumb: true }), download: scratchMediaSrc(item.sessionId, item.id, { download: true }),
    play: (host) => openTakeViewer(host, { kind: 'stitch', sessionId: item.sessionId, mediaId: item.id }),
  }
}

const FINISH_WORDS: Record<string, string> = { fps48: '48 fps', fps60: '60 fps', upscale: 'upscaled', sound: 'new sound', faces: 'faces redone' }

const scriptsCard = (item: ScriptsLibraryItem): Card => {
  const file = itemFileUrl(item.sessionId, { id: item.itemId, rev: item.rev })
  return {
    key: `scripts-take:${item.itemId}`, from: `scripts:${item.sessionId}`, owner: item.sessionName, kind: 'take', createdAt: item.createdAt,
    what: `shot ${item.shot} · ${item.finish ? FINISH_WORDS[item.finish] ?? item.finish : 'take'}`,
    facts: factsOf(item.width && item.height ? `${item.width}×${item.height}` : null, item.seconds ? lengthText(item.seconds * 1000) : null, dateTime(item.createdAt)),
    poster: item.hasPoster ? itemSideSrc(item.sessionId, { id: item.itemId, rev: item.rev }, 'poster.jpg') : null,
    download: `${file}${file.includes('?') ? '&' : '?'}download=1`, path: `video/scripts/${item.sessionId}/pool/${item.itemId}`, href: scriptsPage(item.sessionId),
    play: () => { window.open(file, '_blank', 'noopener') },
  }
}

/** A poster, or a film icon when there is none (or it fails to load). */
function Cover({ card }: { card: Card }) {
  const [missing, setMissing] = useState(false)
  if (card.poster && !missing) return <img src={card.poster} alt="" loading="lazy" draggable={false} onError={() => setMissing(true)} className="size-full object-contain" />
  return <span className="grid size-full place-items-center text-white/40"><Film className="size-8" /></span>
}

const Entry = memo(function Entry({ card }: { card: Card }) {
  const host = usePluginHost()
  const [copied, setCopied] = useState(false)
  async function copy() {
    try { await navigator.clipboard.writeText(card.path); setCopied(true); window.setTimeout(() => setCopied(false), 1500) } catch { /* the clipboard may be blocked */ }
  }
  return <div className="flex flex-col overflow-hidden rounded-lg border border-border bg-card">
    <button type="button" onClick={() => card.play(host)} aria-label={`Play ${card.owner}, ${card.what}, large`} title="Play it large (sound, seek, frame steps)"
      className="group relative aspect-video bg-black outline-none focus-visible:ring-2 focus-visible:ring-ring/50">
      <Cover card={card} />
      <span className="absolute inset-0 grid place-items-center bg-black/0 text-white opacity-0 transition group-hover:bg-black/40 group-hover:opacity-100 group-focus-visible:bg-black/40 group-focus-visible:opacity-100">
        <span className="grid size-11 place-items-center rounded-full bg-black/60"><Play className="ml-0.5 size-5 fill-current" /></span>
      </span>
    </button>
    <div className="space-y-1.5 p-2.5">
      <div className="flex items-center gap-1.5">
        <h3 className="min-w-0 flex-1 truncate font-sans text-ui font-semibold" title={card.owner}>{card.owner}</h3>
        <Badge>{card.what}</Badge>
      </div>
      <p className="text-[10px] text-muted-foreground">{card.facts}</p>
      <div className="flex gap-1.5">
        <Button size="xs" variant="outline" onClick={() => card.play(host)}><Play className="size-3" />Play</Button>
        <Button asChild size="xs" variant="outline"><a href={card.download} download><Download className="size-3" />Download</a></Button>
        <Button size="xs" variant="outline" title={card.path} onClick={() => void copy()}>{copied ? <Check className="size-3" /> : <Copy className="size-3" />}{copied ? 'Copied' : 'Copy path'}</Button>
        <Button asChild size="xs" variant="ghost" className="ml-auto"><PluginLink href={card.href}>Open</PluginLink></Button>
      </div>
    </div>
  </div>
})

/**
 * Every finished video of the workspace, to play large, download or copy the path of: Scratch's rows' chosen takes and stitched
 * strings, Scripts' shots' chosen takes and their finished versions. Filtered by where it was made (Scratch, Scripts, one scratch
 * or script) and by kind.
 */
export function LibraryPage() {
  const scratch = useQuery(scratchLibraryQuery())
  const scripts = useQuery(scriptsLibraryQuery())
  const [remembered, setFrom] = usePluginRemembered('video.library.from', '')
  const [kind, setKind] = usePluginRemembered('video.library.kind', 'all')
  const loading = scratch.isPending || scripts.isPending
  const cards = useMemo(() => [...(scratch.data ?? []).map(scratchCard), ...(scripts.data ?? []).map(scriptsCard)].sort((a, b) => b.createdAt - a.createdAt), [scratch.data, scripts.data])
  // a scratch or script with no videos left (or a place remembered from before) shows everything
  const from = loading || remembered === 'scratch' || remembered === 'scripts' || cards.some((card) => card.from === remembered) ? remembered : ''
  const owners = useMemo(() => {
    const sessions = new Map<string, string>()
    const scriptList = new Map<string, string>()
    for (const card of cards) (card.from.startsWith('scripts:') ? scriptList : sessions).set(card.from, card.owner)
    return { sessions: [...sessions.entries()], scripts: [...scriptList.entries()] }
  }, [cards])
  const shown = useMemo(() => cards.filter((card) =>
    (!from || card.from === from || (from === 'scratch' && card.from.startsWith('scratch:')) || (from === 'scripts' && card.from.startsWith('scripts:')))
    && (kind === 'all' || card.kind === kind)), [cards, from, kind])
  const error = scratch.error ?? scripts.error

  const empty = !loading && !shown.length
    ? <EmptyState icon={Library} title={cards.length ? 'Nothing matches' : 'No videos yet'}>
      {cards.length ? 'Try another place or kind.' : 'The takes and stitched strings of your scratches, and the takes of your scripts, appear here.'}
    </EmptyState>
    : undefined

  return <LibraryFrame title="Library" intro="Every chosen take and stitched string in this workspace, from Scratch and Scripts."
    error={error ? errorMessage(error) : null} loading={loading ? 'the library' : false} empty={empty}
    actions={<>
      <Select aria-label="Made in" containerClassName="w-56" value={from} onChange={(event) => setFrom(event.target.value)}>
        <option value="">Scratch and Scripts</option>
        <optgroup label="Scratch">
          <option value="scratch">All scratches</option>
          {owners.sessions.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
        </optgroup>
        <optgroup label="Scripts">
          <option value="scripts">All scripts</option>
          {owners.scripts.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
        </optgroup>
      </Select>
      <Select aria-label="Kind" containerClassName="w-44" value={kind} onChange={(event) => setKind(event.target.value)}>
        <option value="all">Every kind</option><option value="take">Takes</option><option value="stitch">Stitched strings</option>
      </Select>
    </>}>
    <LibraryGrid min="15rem">
      {shown.map((card) => <Entry key={card.key} card={card} />)}
    </LibraryGrid>
  </LibraryFrame>
}

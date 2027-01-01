import { Check, LoaderCircle, Search } from 'lucide-react'
import { memo, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { TileTitle } from '~/components/gallery/tile-title'
import { useGridCursor, useGridKeys, VirtualGrid, type VirtualGridHandle } from '~/components/gallery/virtual-grid'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Modal } from '~/components/ui/modal'
import { pickKey } from '~/lib/gallery/selection'
import { TILE_BAR } from '~/lib/gallery/window'
import { useAction } from '~/lib/hooks/use-action'
import { cn } from '~/lib/utils'

/**
 * "Pick pictures" in one dialog: a searchable grid of square tiles, a click picks (up to `max`), a footer says how many and
 * confirms. The picture lists differ (a session's renders, a board's faces, the imports, the Scratchpad's sessions); the
 * dialog does not: the owner maps its pictures to `items` and gets the picked keys back.
 *
 *   <PickDialog open={open} onOpenChange={setOpen} title="Attach renders of this session" confirmLabel="Attach" max={4}
 *     items={renders.map((render) => ({ key: render.id, src: renderUrl(render.id, 256), label: render.label }))}
 *     loading={query.isPending} empty="This session has no finished renders yet."
 *     onPick={(keys) => attach(keys)} />
 *
 * `onPick` may be async: the dialog shows Busy while it runs, closes when it ends and keeps itself open, with the message,
 * when it throws. `search` adds a search box: `true` filters `items` here by label and detail; a function is called with the
 * words (trimmed, on every change) and the owner changes `items` (a server search). `groups` adds a list at the left
 * (a session, a folder): an item belongs to the group with its `group` key; the first entry shows everything. `body` replaces
 * the built-in grid when the pictures come from a paged list (the Scratchpad's `ScratchImageGrid`): it gets the picks. `groups`
 * show beside a `body` too (the body gets the selected `group` key to filter by). A group may carry `match(item)` instead of
 * relying on `item.group` (a sub-folder holds its children's pictures), and `depth` to indent it.
 *
 * Replaces the four hand-made dialogs: image-edit/make/client/picker/scratch-image-picker.tsx (groups = sessions, `body` the
 * paged grid), model-studio/client/agent/forge-agent-panel.tsx `RenderPicker`, image-edit/client/agent/edit-agent-panel.tsx
 * `BoardImagePicker` and image-edit/client/import/picker.tsx `ImportPicker` (search, groups = folders). Each keeps its own
 * title, how it turns picked keys into what its caller wants, and drops its `Dialog.Root`.
 */
export type PickItem = {
  key: string
  /** The thumbnail's URL. */
  src: string
  label: string
  /** More words to search for, shown as the tile's tooltip. */
  detail?: string
  /** The group (of `groups`) it belongs to. */
  group?: string
}

export type PickGroup = {
  key: string
  label: string
  count?: number
  /** Decides membership by predicate (a folder with its sub-folders); default: the item's `group` equals the key. Keep the groups stable. */
  match?: (item: PickItem) => boolean
  /** Indents the entry (a sub-folder). */
  depth?: number
}

/** What a `body` is given. */
export type PickBodyApi = {
  picked: ReadonlySet<string>
  toggle(key: string): void
  /** The search words, trimmed. */
  query: string
  /** The selected group's key, or null for all. */
  group: string | null
}

const SIDE = 'w-44'

/** One picture to pick: its square, a check when picked, its label in a bar below. */
const PickTile = memo(function PickTile({ item, edge, picked, cursor, onToggle }: { item: PickItem; edge: number; picked: boolean; cursor: boolean; onToggle: (key: string) => void }) {
  return <div
    data-cursor={cursor ? 'true' : undefined}
    className={cn(
      'relative flex flex-col overflow-hidden rounded-lg border border-border bg-card shadow-xs select-none hover:shadow-md',
      'data-[cursor=true]:shadow-lg data-[cursor=true]:ring-2 data-[cursor=true]:ring-ring/50',
      picked && 'bg-primary/10 outline-2 outline-offset-1 outline-primary',
    )}
    style={{ width: edge }}
  >
    <button type="button" aria-pressed={picked} aria-label={item.label} title={item.detail ? `${item.label}\n${item.detail}` : item.label} onClick={() => onToggle(item.key)}
      className="relative block shrink-0 cursor-pointer bg-muted/50 outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring" style={{ width: edge, height: edge }}>
      <img
        src={item.src}
        alt=""
        draggable={false}
        decoding="async"
        loading="lazy"
        // shown once decoded: no half-drawn image, and a cached one shows at once
        ref={(element) => { if (element?.complete && element.naturalWidth) element.dataset.loaded = 'true' }}
        onLoad={(event) => { event.currentTarget.dataset.loaded = 'true' }}
        className="pointer-events-none absolute inset-0 size-full object-contain opacity-0 transition-opacity duration-150 data-[loaded=true]:opacity-100"
      />
    </button>
    {picked ? <span className="pointer-events-none absolute right-1.5 flex size-5 items-center justify-center rounded-full bg-primary text-primary-foreground shadow" style={{ bottom: TILE_BAR + 6 }} aria-hidden><Check className="size-3.5" /></span> : null}
    <div className="flex shrink-0 items-center border-t border-border/70 px-2 text-[12px] leading-none" style={{ height: TILE_BAR }}><TileTitle text={item.label} /></div>
  </div>
})

export function PickDialog({
  open, onOpenChange, title, description, confirmLabel, items, max = 1, search, groups, allLabel = 'All', loading = false, empty, edge = 120, body, onPick,
}: {
  open: boolean
  onOpenChange(open: boolean): void
  title: string
  description?: string
  confirmLabel: string
  items: readonly PickItem[]
  /** How many pictures may be picked; 1 (default) makes a click replace the pick. */
  max?: number
  search?: boolean | ((query: string) => void)
  groups?: readonly PickGroup[]
  /** The first group's label (it shows everything). */
  allLabel?: string
  loading?: boolean
  /** Shown when there is nothing to pick (a different line while searching says nothing matches). */
  empty?: ReactNode
  /** The tile's side asked for, px. */
  edge?: number
  /** Replaces the grid (and its search filtering and groups) with the owner's own list. */
  body?(api: PickBodyApi): ReactNode
  onPick(keys: readonly string[]): void | Promise<void>
}) {
  const [picked, setPicked] = useState<readonly string[]>([])
  const [query, setQuery] = useState('')
  const [group, setGroup] = useState<string | null>(null)
  const action = useAction()
  const maxRef = useRef(max)
  maxRef.current = max
  // a fresh start each time it opens
  useEffect(() => {
    if (!open) return
    setPicked([])
    setQuery('')
    setGroup(null)
    action.clear()
  }, [open]) // eslint-disable-line react-hooks/exhaustive-deps

  const words = query.trim()
  const onSearch = typeof search === 'function' ? search : null
  const searchRef = useRef(onSearch)
  searchRef.current = onSearch
  const changeQuery = useCallback((value: string) => {
    setQuery(value)
    searchRef.current?.(value.trim())
  }, [])

  const shown = useMemo(() => {
    const needle = search === true ? words.toLowerCase() : ''
    const chosen = group === null ? null : groups?.find((entry) => entry.key === group)
    const inGroup = (item: PickItem) => group === null || (chosen?.match ? chosen.match(item) : item.group === group)
    return items.filter((item) => inGroup(item) && (!needle || `${item.label} ${item.detail ?? ''}`.toLowerCase().includes(needle)))
  }, [items, group, groups, search, words])
  const pickedSet = useMemo(() => new Set(picked), [picked])
  const toggle = useCallback((key: string) => setPicked((now) => pickKey(now, key, maxRef.current)), [])

  const grid = useRef<VirtualGridHandle>(null)
  const getKey = useCallback((item: PickItem) => item.key, [])
  const cursor = useGridCursor(shown, getKey)
  const itemsRef = useRef(shown)
  itemsRef.current = shown
  const toggleAt = useCallback((index: number) => { const item = itemsRef.current[index]; if (item) toggle(item.key) }, [toggle])
  const onKeyDown = useGridKeys({
    grid, count: shown.length, cursorIndex: cursor.index, onCursor: cursor.setIndex, onOpen: toggleAt, onToggle: toggleAt,
    onSelectAll: max > 1 ? () => setPicked(shown.slice(0, max).map((item) => item.key)) : undefined,
    onClear: () => setPicked([]), hasSelection: picked.length > 0,
  })
  const rootProps = useMemo(() => ({ onKeyDown }), [onKeyDown])
  const click = useCallback((key: string) => { cursor.setKey(key); toggle(key) }, [cursor.setKey, toggle]) // eslint-disable-line react-hooks/exhaustive-deps

  const confirm = () => {
    void action.run(async () => {
      await onPick(picked)
      onOpenChange(false)
    })
  }

  const side = groups?.length
    ? <nav aria-label="Groups" className={cn('shrink-0 space-y-0.5 overflow-y-auto border-r border-border p-2', SIDE)}>
        {[{ key: null as string | null, label: allLabel, count: undefined as number | undefined, depth: 0 as number | undefined }, ...groups].map((entry) => <button key={entry.key ?? 'all'} type="button" aria-pressed={group === entry.key} onClick={() => setGroup(entry.key)} style={entry.depth ? { paddingLeft: 8 + entry.depth * 12 } : undefined}
          className={cn('flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-small', group === entry.key ? 'bg-accent text-foreground' : 'text-muted-foreground hover:bg-muted hover:text-foreground')}>
          <span className="min-w-0 flex-1 truncate">{entry.label}</span>{entry.count !== undefined ? <span className="text-[10px] tabular-nums">{entry.count}</span> : null}
        </button>)}
      </nav>
    : null

  return <Modal
    open={open}
    onOpenChange={onOpenChange}
    title={title}
    description={description}
    width="xl"
    height="46rem"
    bodyClassName="flex flex-col overflow-hidden"
    footer={<>
      <span className="mr-auto min-w-0 truncate text-small text-muted-foreground tabular-nums">
        {picked.length}{max > 1 ? ` of ${max}` : ''} selected
        {action.error ? <span role="alert" className="ml-3 text-destructive">{action.error}</span> : null}
      </span>
      <Button variant="outline" size="sm" disabled={action.busy} onClick={() => onOpenChange(false)}>Cancel</Button>
      <Button size="sm" disabled={action.busy || !picked.length} onClick={confirm}>{action.busy ? <LoaderCircle className="size-3.5 animate-spin" /> : null}{confirmLabel}{picked.length > 1 ? ` (${picked.length})` : ''}</Button>
    </>}
  >
    {search ? <div className="shrink-0 border-b border-border px-4 py-2">
      <div className="relative"><Search className="pointer-events-none absolute top-2.5 left-2.5 size-3.5 text-muted-foreground" />
        <Input aria-label="Search" data-autofocus value={query} onChange={(event) => changeQuery(event.target.value)} placeholder="Search" className="h-8 pl-8 text-small" /></div>
    </div> : null}
    <div className="flex min-h-0 flex-1">
      {side}
      {body
        ? body({ picked: pickedSet, toggle, query: words, group })
        : <VirtualGrid
            items={shown}
            getKey={getKey}
            edge={edge}
            loading={loading}
            cursorKey={cursor.key}
            gridRef={grid}
            rootProps={rootProps}
            label="Pictures to pick"
            className="flex-1"
            empty={typeof empty === 'string' || empty === undefined
              ? <p className="p-8 text-center text-small text-muted-foreground">{words ? 'Nothing matches.' : empty ?? 'Nothing to pick yet.'}</p>
              : empty}
            renderPending={({ edge: side }) => <div className="animate-pulse rounded-lg border border-border bg-muted/50" style={{ width: side, height: side + TILE_BAR }} />}
            renderItem={(item, cell) => <PickTile item={item} edge={cell.edge} picked={pickedSet.has(item.key)} cursor={cell.cursor} onToggle={click} />}
          />}
    </div>
  </Modal>
}

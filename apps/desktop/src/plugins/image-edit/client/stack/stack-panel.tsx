import { useQuery, useQueryClient } from '@tanstack/react-query'
import { editPictureRef } from '~/plugins/image-edit/contracts/picture'
import { X } from 'lucide-react'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { LoadingLine } from '~/components/ui/empty-state'
import { errorMessage, plural } from '~/lib/format'
import { thumbnailEdge } from '~/lib/gallery/window'
import { useHotkeys } from '~/lib/hooks/use-hotkeys'
import type { ImageJob } from '~/lib/image-runs/types'
import { imageDetailCapability } from '~/lib/plugins/capabilities/image-detail'
import { usePluginHost } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import {
  cancelEditWork, discardEditVersions, editBoardQuery, editStackQuery, makeEditOriginal, pickEditVersion, retryEditVersion, splitEditVersion,
} from '~/plugins/image-edit/client/api'
import { openVersionWindow } from '~/plugins/image-edit/client/viewer/version-window'
import type { EditStack, EditVersion } from '~/plugins/image-edit/contracts/types'
import { QuickActions } from './quick-actions'
import { sizeText, VersionTile, type VersionActionHandlers } from './version-tile'
import { VersionView } from './version-view'

const TILE_THUMB = 200

function originText(stack: EditStack) {
  const origin = stack.origin
  return origin.by === 'file' ? `From the file ${origin.filename}` : origin.by === 'library' ? `From a gallery · ${origin.label}` : origin.by === 'picture' ? `From a picture · ${origin.label}` : 'Split out of another stack'
}

/**
 * The stack's square: opens over the gallery with every version of one picture as a grid of squares (the original first,
 * then in the order they were made; versions one request made share a thin coloured top edge). A click shows a version
 * large in the same square (←/→ move through them); the footer starts new work from the pick or from the version "Use as
 * start" chose. Esc, the × or a click outside closes it (Esc first leaves the large view).
 */
export function StackPanel({ boardId, stackId, jobs, onClose, onOpenStack }: {
  boardId: string
  stackId: string
  jobs: ReadonlyMap<string, ImageJob>
  onClose(): void
  onOpenStack(stackId: string): void
}) {
  const policies = usePolicies()
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const stackQuery = useQuery(editStackQuery(boardId, stackId))
  const stack = stackQuery.data ?? null

  // the square: as large as the gallery area allows, less a margin
  const wrapRef = useRef<HTMLDivElement | null>(null)
  const [side, setSide] = useState(0)
  useLayoutEffect(() => {
    const element = wrapRef.current
    if (!element) return
    const measure = () => setSide(Math.max(280, Math.min(element.clientWidth, element.clientHeight) - 32))
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  const [viewing, setViewing] = useState<string | null>(null)
  const [fromId, setFromId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [discarding, setDiscarding] = useState<EditVersion | null>(null)
  const [replacing, setReplacing] = useState<EditVersion | null>(null)
  const [pixelRatio] = useState(() => typeof window === 'undefined' ? 1 : window.devicePixelRatio || 1)
  const thumb = thumbnailEdge(TILE_THUMB, pixelRatio, policies.ui.gallery.thumbnails.edges)

  // a stack that is gone (deleted from the toolbar or by the agent) closes its panel
  useEffect(() => {
    if (stackQuery.isSuccess && !stack) onClose()
  }, [stackQuery.isSuccess, stack, onClose])

  const versions = useMemo(() => {
    if (!stack) return []
    const original = stack.versions.find((version) => version.id === stack.original)
    return [...(original ? [original] : []), ...stack.versions.filter((version) => version !== original && !version.improved)]
  }, [stack])
  // improved versions: outputs kept apart from the history, never worked from
  const improved = useMemo(() => stack ? stack.versions.filter((version) => version.improved) : [], [stack])
  const stepping = useMemo(() => [...versions, ...improved], [versions, improved])
  const improvedLost = improved.filter((version) => version.status !== 'failed' && version.status !== 'cancelled').length
  const shown = viewing ? stepping.find((version) => version.id === viewing) ?? null : null
  const pick = stack ? stack.versions.find((version) => version.id === stack.pick) ?? null : null
  const chosen = fromId ? versions.find((version) => version.id === fromId && version.status === 'complete' && !version.improved) ?? null : null
  const from = chosen ?? pick

  const refresh = useCallback(async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: editStackQuery(boardId, stackId).queryKey }),
      queryClient.invalidateQueries({ queryKey: editBoardQuery(boardId).queryKey }),
    ])
  }, [queryClient, boardId, stackId])

  // handlers keep their identity (tiles are memoized); they read the latest through a ref
  const latest = useRef({ stack, boardId, stackId, refresh, policies, host })
  latest.current = { stack, boardId, stackId, refresh, policies, host }
  const handlers = useMemo<VersionActionHandlers>(() => {
    const run = async (work: () => Promise<unknown>) => {
      setError(null)
      try { await work() } catch (caught) { setError(errorMessage(caught)) }
      await latest.current.refresh()
    }
    const ids = () => ({ boardId: latest.current.boardId, stackId: latest.current.stackId })
    return {
      pick: (version) => void run(() => pickEditVersion({ data: { ...ids(), versionId: version.id } })),
      makeOriginal: (version, replace) => replace ? setReplacing(version) : void run(() => makeEditOriginal({ data: { ...ids(), versionId: version.id, replace: false } })),
      useAsStart: (version) => setFromId(version.id),
      split: (version) => void run(() => splitEditVersion({ data: { ...ids(), versionId: version.id } })),
      discard: (version) => setDiscarding(version),
      view: (version) => {
        const { stack, boardId, host, policies } = latest.current
        if (stack) openVersionWindow(boardId, stack.id, stack.name, version, policies, host)
      },
      retry: (version) => void run(() => retryEditVersion({ data: { ...ids(), versionId: version.id } })),
      stop: (version) => void run(() => cancelEditWork({ data: { boardId: latest.current.boardId, versionId: version.id } })),
      canSendToDetail: () => latest.current.host.capabilities.get(imageDetailCapability) !== undefined,
      sendToDetail: (version) => {
        const { stack, boardId, host } = latest.current
        host.capabilities.get(imageDetailCapability)?.open([{ kind: 'picture', ref: editPictureRef(boardId, latest.current.stackId, version.id), label: stack?.name ?? version.label }])
      },
    }
  }, [])
  const clearError = useCallback(() => setError(null), [])
  const open = useCallback((version: EditVersion) => setViewing(version.id), [])
  const closeView = useCallback(() => setViewing(null), [])

  // keys: Esc leaves the large view, then closes; ←/→ move through the versions in the large view
  const index = shown ? stepping.findIndex((version) => version.id === shown.id) : -1
  const position = useMemo(() => ({ index, total: stepping.length }), [index, stepping.length])
  const previousId = stepping[index - 1]?.id ?? null
  const nextId = stepping[index + 1]?.id ?? null
  const previous = useMemo(() => previousId ? () => setViewing(previousId) : null, [previousId])
  const next = useMemo(() => nextId ? () => setViewing(nextId) : null, [nextId])
  const dialogOpen = discarding !== null || replacing !== null
  useHotkeys({
    Escape: (event) => {
      if (dialogOpen) return
      event.preventDefault()
      if (shown) setViewing(null)
      else onClose()
    },
    ArrowLeft: (event) => { if (!dialogOpen && shown) { event.preventDefault(); previous?.() } },
    ArrowRight: (event) => { if (!dialogOpen && shown) { event.preventDefault(); next?.() } },
  })

  const original = stack?.versions.find((version) => version.id === stack.original) ?? null
  const done = versions.filter((version) => version.status === 'complete').length
  const doneImproved = improved.filter((version) => version.status === 'complete').length
  const waiting = stack ? stack.versions.filter((version) => version.status === 'queued' || version.status === 'running').length : 0

  return <div
    ref={wrapRef}
    className="absolute inset-0 z-20 flex items-center justify-center bg-background/60 backdrop-blur-[1px]"
    onMouseDown={(event) => { if (event.target === event.currentTarget) onClose() }}
  >
    <section
      role="dialog"
      aria-label={stack ? `${stack.name}, its versions` : 'Versions'}
      className="flex min-h-0 flex-col overflow-hidden rounded-2xl border border-border bg-popover text-popover-foreground shadow-2xl"
      style={{ width: side || undefined, height: side || undefined, visibility: side ? 'visible' : 'hidden' }}
    >
      <header className="flex shrink-0 items-center gap-3 border-b border-border px-3 py-2">
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-ui font-semibold" title={stack?.name}>{stack?.name ?? 'Versions'}</h2>
          {stack
            ? <p className="truncate text-small text-muted-foreground">
                {originText(stack)}
                {stack.origin.by === 'split' ? <> · <button type="button" className="underline-offset-2 hover:underline" onClick={() => onOpenStack((stack.origin as { stackId: string }).stackId)}>Open it</button></> : null}
                {original && sizeText(original) ? ` · original ${sizeText(original)}` : ''} · {plural(done, 'version')}{doneImproved ? ` · ${doneImproved} improved` : ''}{waiting ? ` · ${waiting} in the queue` : ''}
              </p>
            : null}
        </div>
        <Button size="icon-sm" variant="ghost" aria-label="Close" title="Close (Esc)" onClick={onClose}><X className="size-4" /></Button>
      </header>

      <ErrorLine variant="banner" message={error} onClear={clearError} className="mx-3 mt-2 shrink-0" />

      {!stack
        ? <LoadingLine what="versions" className="m-auto" />
        : shown
          ? <VersionView
              boardId={boardId}
              stack={stack}
              version={shown}
              job={jobs.get(shown.id) ?? null}
              handlers={handlers}
              position={position}
              onBack={closeView}
              onStep={{ previous, next }}
              onGoto={open}
            />
          : <div className="gallery-grid min-h-0 flex-1 overflow-y-auto p-3">
              <div className="grid gap-2" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))' }}>
                {versions.map((version) => <VersionTile
                  key={version.id}
                  boardId={boardId}
                  stackId={stack.id}
                  version={version}
                  thumb={thumb}
                  isOriginal={version.id === stack.original}
                  isPick={version.id === stack.pick}
                  isStart={version.id === from?.id && from.id !== stack.pick}
                  job={jobs.get(version.id) ?? null}
                  handlers={handlers}
                  label={version.label}
                  stackName={stack.name}
                  onOpen={open}
                />)}
              </div>
              {improved.length
                ? <section className="mt-4 border-t border-border pt-3" aria-label="Improved versions">
                    <h3 className="text-ui font-semibold">Improved</h3>
                    <p className="mb-2 text-small text-muted-foreground">Not editable. Editing this picture removes them.</p>
                    <div className="grid gap-2" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))' }}>
                      {improved.map((version) => <VersionTile
                        key={version.id}
                        boardId={boardId}
                        stackId={stack.id}
                        version={version}
                        thumb={thumb}
                        isOriginal={false}
                        isPick={false}
                        isStart={false}
                        job={jobs.get(version.id) ?? null}
                        handlers={handlers}
                        label={`${version.label}${sizeText(version) ? ` · ${sizeText(version)}` : ''}`}
                        stackName={stack.name}
                        onOpen={open}
                      />)}
                    </div>
                  </section>
                : null}
            </div>}

      {stack ? <QuickActions boardId={boardId} stackId={stack.id} from={from} fromIsPick={!from || from.id === stack.pick} improved={improvedLost} compact={side < 560} onResetFrom={() => setFromId(null)} /> : null}
    </section>

    <ConfirmDialog
      open={discarding !== null}
      onOpenChange={(next) => { if (!next) setDiscarding(null) }}
      title="Throw this version out?"
      description={discarding ? `"${discarding.label}" is deleted for good. Versions made from it now come from the one it came from.` : undefined}
      confirmLabel="Throw out"
      destructive
      onConfirm={async () => {
        if (!discarding) return
        const target = discarding
        if (viewing === target.id) setViewing(null)
        if (fromId === target.id) setFromId(null)
        try { await discardEditVersions({ data: { boardId, stackId, versionIds: [target.id] } }) } finally { await refresh() }
      }}
    />
    <ConfirmDialog
      open={replacing !== null}
      onOpenChange={(next) => { if (!next) setReplacing(null) }}
      title="Replace the original?"
      description={replacing ? `"${replacing.label}" becomes the original and the old original is deleted for good. The versions made from it now come from the new one.` : undefined}
      confirmLabel="Replace original"
      destructive
      onConfirm={async () => {
        if (!replacing) return
        try { await makeEditOriginal({ data: { boardId, stackId, versionId: replacing.id, replace: true } }) } finally { await refresh() }
      }}
    />
  </div>
}

import { useQuery } from '@tanstack/react-query'
import { ImagePlus, LoaderCircle, Plus, Wand } from 'lucide-react'
import { useCallback, useState } from 'react'
import { ItemCard } from '~/components/library/item-card'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { PictureDropZone } from '~/components/pictures/drag'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { errorMessage, plural } from '~/lib/format'
import type { DraggedPicture } from '~/lib/pictures/types'
import { refsOf } from '~/plugins/image-edit/client/add-from-imports'
import { usePluginHost } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { addDetailPictures, createDetailSession, detailSessionsQuery, detailVersionUrl } from '~/plugins/image-edit/client/detail-api'
import { detailPage } from '~/plugins/image-edit/contracts/paths'
import { DeleteDetailSessionDialog, NewDetailSessionDialog } from './session-dialogs'

/** The landing of /image/edit/detail: every session as a card. A picture dragged onto the page starts a new session with it as the main picture. */
export function DetailSessionsPage() {
  const host = usePluginHost()
  const nameChars = usePolicies().validation.nameChars
  const sessions = useQuery(detailSessionsQuery)
  const [creating, setCreating] = useState(false)
  const [doomed, setDoomed] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const closeDoomed = useCallback(() => setDoomed(null), [])

  const dropped = useCallback(async (pictures: DraggedPicture[]) => {
    if (!pictures.length) return
    setError(null)
    setBusy(true)
    try {
      const first = pictures[0]!.label
      const session = await createDetailSession({ data: { name: first.trim().slice(0, nameChars) || `Session ${new Date().toLocaleDateString()}` } })
      await addDetailPictures({ data: { sessionId: session.id, pictures: refsOf(pictures), role: 'main' } })
      await host.navigation.open(detailPage(session.id))
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      setBusy(false)
    }
  }, [host, nameChars])

  return <PictureDropZone onDrop={dropped} label="Drop a picture to start a session with it" className="h-full min-h-0">
    <LibraryPage
      title="Image detail"
      intro="Work on one picture with named reference pictures: put things onto it, turn the camera, relight, extend, enhance. Every version keeps its history."
      actions={<Button onClick={() => setCreating(true)}><Plus className="size-3.5" />New session</Button>}
      toolbar={busy ? <p role="status" className="flex items-center gap-1.5 text-small text-primary"><LoaderCircle className="size-3.5 animate-spin" />Starting a session</p> : null}
      error={error ?? (sessions.error ? errorMessage(sessions.error) : null)}
      loading={sessions.isPending ? 'sessions' : false}
      empty={sessions.data && !sessions.data.length
        ? <EmptyState icon={ImagePlus} title="No sessions yet">Drag a picture anywhere on this page to start a session with it, or make an empty one.</EmptyState>
        : undefined}
    >
      <LibraryGrid>
        {sessions.data?.map((session) => <ItemCard key={session.id} id={session.id} href={detailPage(session.id)} aspect="4/3" fallbackIcon={Wand}
          cover={session.main ? detailVersionUrl(session.id, session.main.versionId, 480) : null} title={session.name} subtitle={session.description}
          meta={`${plural(session.versions, 'version')} · ${plural(session.references, 'reference')}${session.queued ? ` · ${session.queued} queued` : ''} · ${new Date(session.updatedAt).toLocaleDateString()}`}
          busy={session.queued > 0} onDelete={setDoomed} deleteLabel="Delete session" />)}
      </LibraryGrid>
    </LibraryPage>
    <NewDetailSessionDialog open={creating} onOpenChange={setCreating} />
    <DeleteDetailSessionDialog sessionId={doomed} onClose={closeDoomed} />
  </PictureDropZone>
}

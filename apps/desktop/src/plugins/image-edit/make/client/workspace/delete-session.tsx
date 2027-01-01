import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { deleteImageSession, imageSessionsQuery } from '~/plugins/image-edit/make/client/api'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { MAKE_HOME, makeSessionPage } from '~/plugins/image-edit/contracts/paths'

/**
 * Confirms and permanently deletes an image session (every image, its metadata and the agent
 * conversation; the workspace keeps no copy). Running work is stopped first; its tab closes, and
 * the session's own page moves to the session list.
 */
export function DeleteSessionDialog({ sessionId, onClose }: { sessionId: string | null; onClose: () => void }) {
  const sessions = useQuery(imageSessionsQuery)
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const session = sessions.data?.find((item) => item.id === sessionId)
  const images = session ? `${session.imageCount} ${session.imageCount === 1 ? 'image' : 'images'}` : 'images'

  async function remove(id: string) {
    await deleteImageSession({ data: { sessionId: id } })
    const page = makeSessionPage(id)
    if (pathname === page) await host.navigation.open(MAKE_HOME)
    host.tabs.closeUnder(page)
    for (const key of [['image-session', id], ['scratch-images', id], ['scratch-image-metadata', id]]) queryClient.removeQueries({ queryKey: key })
    await queryClient.invalidateQueries({ queryKey: ['image-sessions'] })
    void queryClient.invalidateQueries({ queryKey: ['scratch-images', 'all'] })
  }

  return <ConfirmDialog
    open={Boolean(sessionId)}
    onOpenChange={(open) => { if (!open) onClose() }}
    destructive
    title={`Delete ${session?.name ?? 'this session'}?`}
    description={<>
      Permanently deletes its {images} and the agent chat with its context.{session?.running ? ' The image being made now is stopped.' : ''}
      <span className="mt-2 block font-medium text-foreground">There is no trash. This can't be undone.</span>
    </>}
    confirmLabel="Delete forever"
    onConfirm={() => sessionId ? remove(sessionId) : undefined}
  />
}

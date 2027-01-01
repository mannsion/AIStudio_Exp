import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ImagePlus, LoaderCircle, Plus, WandSparkles } from 'lucide-react'
import { useCallback, useState } from 'react'
import { ItemCard } from '~/components/library/item-card'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { PictureDropZone } from '~/components/pictures/drag'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { errorMessage, plural } from '~/lib/format'
import type { DraggedPicture } from '~/lib/pictures/types'
import { usePluginHost } from '~/lib/plugins/host/context'
import { addPictures, createEditBoard, editBoardsQuery } from '~/plugins/image-edit/client/api'
import { refsOf } from '~/plugins/image-edit/client/add-from-imports'
import { boardPage } from '~/plugins/image-edit/contracts/paths'
import { DeleteBoardDialog, NewBoardDialog } from './board-dialogs'

/** The landing of Bulk: every board as a card. Pictures dragged on the page start a new board named after the day. */
export function BoardsPage() {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const boards = useQuery(editBoardsQuery)
  const [creating, setCreating] = useState(false)
  const [doomed, setDoomed] = useState<string | null>(null)
  const [adding, setAdding] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const closeDoomed = useCallback(() => setDoomed(null), [])

  // pictures dropped on the page start a new board with them
  const dropped = useCallback(async (pictures: DraggedPicture[]) => {
    if (!pictures.length) return
    setError(null)
    setAdding(true)
    try {
      const board = await createEditBoard({ data: { name: `Board ${new Date().toLocaleDateString()}` } })
      await addPictures({ data: { boardId: board.id, pictures: refsOf(pictures) } })
      void queryClient.invalidateQueries({ queryKey: ['edit-boards'] })
      await host.navigation.open(boardPage(board.id))
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      setAdding(false)
    }
  }, [host, queryClient])

  return <PictureDropZone onDrop={dropped} label="Drop pictures to start a new board" className="h-full min-h-0">
    <LibraryPage
      title="Bulk"
      intro="Drag pictures in, then edit, fill, resize and enhance them. Every picture keeps its whole history."
      actions={<Button onClick={() => setCreating(true)}><Plus className="size-3.5" />New board</Button>}
      toolbar={adding ? <p role="status" className="flex items-center gap-1.5 text-small text-primary"><LoaderCircle className="size-3.5 animate-spin" />Starting a board</p> : null}
      error={error ?? (boards.error ? errorMessage(boards.error) : null)}
      loading={boards.isPending ? 'boards' : false}
      empty={boards.data && !boards.data.length
        ? <EmptyState icon={ImagePlus} title="No boards yet">Drag pictures anywhere on this page to start a board with them, or make an empty one.</EmptyState>
        : undefined}
    >
      <LibraryGrid>
        {boards.data?.map((board) => <ItemCard key={board.id} id={board.id} href={boardPage(board.id)} fallbackIcon={WandSparkles} title={board.name} subtitle={board.description}
          meta={`${plural(board.stacks, 'picture')}${board.queued ? ` · ${board.queued} queued` : ''} · ${new Date(board.updatedAt).toLocaleDateString()}`}
          busy={board.queued > 0} onDelete={setDoomed} deleteLabel="Delete board" />)}
      </LibraryGrid>
    </LibraryPage>
    <NewBoardDialog open={creating} onOpenChange={setCreating} />
    <DeleteBoardDialog boardId={doomed} onClose={closeDoomed} />
  </PictureDropZone>
}

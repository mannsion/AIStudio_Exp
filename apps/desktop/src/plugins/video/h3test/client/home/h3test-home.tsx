import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Plus, Zap } from 'lucide-react'
import { type FormEvent, useCallback, useMemo, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { RenameFolderDialog } from '~/components/library/folder-dialogs'
import { ItemCard } from '~/components/library/item-card'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { ago, errorMessage, plural } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { H3TEST_HOME, h3testPage } from '~/plugins/video/contracts/paths'
import type { ScratchSummary } from '~/plugins/video/scratch/contracts/types'
import { scratchListQuery, scratchMediaSrc, scratchTakeSrc } from '~/plugins/video/scratch/client/api'
import { scratchCalls } from '~/plugins/video/scratch/client/calls'

const coverSrc = (item: ScratchSummary) => item.cover ? 'take' in item.cover ? scratchTakeSrc(item.id, item.cover.take, 'poster') : scratchMediaSrc(item.id, item.cover.media, { thumb: true }) : null

/** Starts an H3Test session (a Scratch session of kind 'test') with the name it is given, and opens it. */
export function NewH3TestDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const policies = usePolicies()
  const [name, setName] = useState('')
  const { run, busy, error } = useAction()
  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim()) return
    void run(async () => {
      const session = await scratchCalls.create({ kind: 'test', name: name.trim() })
      await queryClient.invalidateQueries({ queryKey: scratchListQuery().queryKey })
      await host.navigation.open(h3testPage(session.id))
      onOpenChange(false)
    })
  }
  return <Modal open={open} onOpenChange={onOpenChange} title="New session" description="One MiniMax H3 shot, set up once and rendered with Fastest, Turbo NSFW, Quality or any other recipe." width="sm">
    <ModalForm onSubmit={submit} onCancel={() => onOpenChange(false)} submitLabel="Create session" busy={busy} disabled={!name.trim()} error={error}>
      <FormField size="sm" label="Name">
        <Input aria-label="Name" autoFocus value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} placeholder="e.g. Rooftop kiss" />
      </FormField>
    </ModalForm>
  </Modal>
}

/** Names an H3Test session (the tree's Rename; the page's own name renames it in place too). */
export function RenameH3TestDialog({ sessionId, name, onClose }: { sessionId: string; name: string; onClose: () => void }) {
  const queryClient = useQueryClient()
  return <RenameFolderDialog open onOpenChange={(open) => { if (!open) onClose() }} title="Rename session" intro="The name the workspace tree and the tab show." folder={{ name }}
    save={async ({ name: next }) => {
      await scratchCalls.change(sessionId, { kind: 'name', name: next.trim() })
      await queryClient.invalidateQueries({ queryKey: scratchListQuery().queryKey })
    }} />
}

/** Confirms and permanently deletes an H3Test session (its takes, bin and Bit's chat; running work stops first). */
export function DeleteH3TestDialog({ sessionId, onClose }: { sessionId: string | null; onClose: () => void }) {
  const list = useQuery(scratchListQuery())
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const session = list.data?.find((item) => item.id === sessionId)
  async function remove(id: string) {
    await scratchCalls.remove(id)
    const page = h3testPage(id)
    if (pathname === page) await host.navigation.open(H3TEST_HOME)
    host.tabs.closeUnder(page)
    queryClient.removeQueries({ queryKey: ['video-scratch', id] })
    await queryClient.invalidateQueries({ queryKey: scratchListQuery().queryKey })
  }
  return <ConfirmDialog open={Boolean(sessionId)} onOpenChange={(open) => { if (!open) onClose() }} destructive title={`Delete ${session?.name ?? 'this session'}?`}
    description={<>Permanently deletes its {session ? plural(session.takes, 'take') : 'takes'}, its bin and Bit's chat. Work that is running stops first.
      <span className="mt-2 block font-medium text-foreground">There is no trash. This can't be undone.</span></>}
    confirmLabel="Delete forever" onConfirm={() => sessionId ? remove(sessionId) : undefined} />
}

/** /video/h3test: the H3Test sessions as cards and a big button that starts a new one. */
export function H3TestHome() {
  const list = useQuery(scratchListQuery())
  const [creating, setCreating] = useState(false)
  const [doomed, setDoomed] = useState<string | null>(null)
  const sessions = useMemo(() => [...(list.data ?? [])].filter((item) => item.kind === 'test').sort((a, b) => b.updatedAt - a.updatedAt), [list.data])
  const refetch = list.refetch
  const retry = useCallback(() => { void refetch() }, [refetch])
  const start = <Button size="lg" onClick={() => setCreating(true)}><Plus className="size-4" />New session</Button>
  return <>
    <LibraryPage title="H3Test" intro="Play with one MiniMax H3 shot at a time: Fastest, Turbo NSFW and Quality in one click."
      actions={start} error={list.error ? errorMessage(list.error) : null} onRetry={retry} loading={list.isPending && 'sessions'}
      empty={sessions.length ? undefined : <EmptyState icon={Zap} title="No sessions yet." action={start}>
        Start one, set up a shot and try it three ways.
      </EmptyState>}>
      <LibraryGrid min="15rem">
        {sessions.map((item) => <ItemCard key={item.id} id={item.id} href={h3testPage(item.id)} cover={coverSrc(item)} fallbackIcon={Zap} aspect="16/9"
          title={item.name} coverBadge={plural(item.takes, 'take')} meta={ago(item.updatedAt)} onDelete={setDoomed} deleteLabel="Delete this session" />)}
      </LibraryGrid>
    </LibraryPage>
    <DeleteH3TestDialog sessionId={doomed} onClose={() => setDoomed(null)} />
    {creating ? <NewH3TestDialog open onOpenChange={setCreating} /> : null}
  </>
}

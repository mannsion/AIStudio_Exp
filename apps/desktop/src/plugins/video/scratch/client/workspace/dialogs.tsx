import { useQuery, useQueryClient } from '@tanstack/react-query'
import { type FormEvent, useId, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Select } from '~/components/ui/select'
import { plural } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { scratchListQuery } from '../api'
import { scratchCalls } from '../calls'
import { SCRATCH_HOME, scratchPage } from '~/plugins/video/contracts/paths'

/** A new scratch session: an optional name, optionally a copy of another one's setup. It opens when it is made. */
export function NewScratchDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const policies = usePolicies()
  // a new string starts from another string, never from an H3Test session
  const list = useQuery({ ...scratchListQuery(), select: (items) => items.filter((item) => item.kind !== 'test') })
  const [name, setName] = useState('')
  const [from, setFrom] = useState('')
  const { run, busy, error } = useAction()
  const nameId = useId()
  const fromId = useId()
  function submit(event: FormEvent) {
    event.preventDefault()
    void run(async () => {
      const session = await scratchCalls.create({ ...(name.trim() ? { name: name.trim() } : {}), ...(from ? { from } : {}) })
      await queryClient.invalidateQueries({ queryKey: scratchListQuery().queryKey })
      await host.navigation.open(scratchPage(session.id))
      onOpenChange(false)
    })
  }
  return <Modal open={open} onOpenChange={onOpenChange} title="New scratch" description="A playground for MiniMax H3 clips: words, pictures, sound and Bit." width="sm">
    <ModalForm onSubmit={submit} onCancel={() => onOpenChange(false)} submitLabel="Start scratching" busy={busy} error={error}>
      <FormField size="sm" label="Name" htmlFor={nameId}>
        <Input id={nameId} aria-label="Name" value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} placeholder="Optional: e.g. Lighthouse storm" />
      </FormField>
      {list.data?.length
        ? <FormField size="sm" label="Start from" htmlFor={fromId} hint="A copy takes the setup, the words and the media the draft uses; the takes stay behind.">
          <Select id={fromId} aria-label="Start from" value={from} onChange={(event) => setFrom(event.target.value)}>
            <option value="">A blank scratch</option>
            {list.data.map((item) => <option key={item.id} value={item.id}>Copy of {item.name} ({plural(item.takes, 'take')})</option>)}
          </Select>
        </FormField>
        : null}
    </ModalForm>
  </Modal>
}

/** Confirms and permanently deletes a scratch session (its takes, bin and Bit's chat; running work stops first). */
export function DeleteScratchDialog({ sessionId, onClose }: { sessionId: string | null; onClose: () => void }) {
  const list = useQuery(scratchListQuery())
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const session = list.data?.find((item) => item.id === sessionId)
  async function remove(id: string) {
    await scratchCalls.remove(id)
    const page = scratchPage(id)
    if (pathname === page) await host.navigation.open(SCRATCH_HOME)
    host.tabs.closeUnder(page)
    queryClient.removeQueries({ queryKey: ['video-scratch', id] })
    await queryClient.invalidateQueries({ queryKey: scratchListQuery().queryKey })
  }
  return <ConfirmDialog open={Boolean(sessionId)} onOpenChange={(open) => { if (!open) onClose() }} destructive title={`Delete ${session?.name ?? 'this scratch'}?`}
    description={<>Permanently deletes its {session ? plural(session.takes, 'take') : 'takes'}, its bin and Bit's chat. Work that is running stops first.
      <span className="mt-2 block font-medium text-foreground">There is no trash. This can't be undone.</span></>}
    confirmLabel="Delete forever" onConfirm={() => sessionId ? remove(sessionId) : undefined} />
}

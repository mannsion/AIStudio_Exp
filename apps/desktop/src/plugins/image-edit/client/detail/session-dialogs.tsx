import { useQuery, useQueryClient } from '@tanstack/react-query'
import { type FormEvent, useId, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Textarea } from '~/components/ui/textarea'
import { useAction } from '~/lib/hooks/use-action'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { createDetailSession, deleteDetailSession, detailSessionsQuery } from '~/plugins/image-edit/client/detail-api'
import { DETAIL_HOME, detailPage } from '~/plugins/image-edit/contracts/paths'

function NewSessionForm({ onDone }: { onDone: () => void }) {
  const policies = usePolicies()
  const host = usePluginHost()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const { busy, error, run } = useAction()

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim()) return
    void run(async () => {
      const session = await createDetailSession({ data: { name: name.trim(), ...(description.trim() ? { description: description.trim() } : {}) } })
      await host.navigation.open(detailPage(session.id))
      onDone()
    })
  }

  return <ModalForm onSubmit={submit} onCancel={onDone} submitLabel="Create session" busy={busy} disabled={!name.trim()} error={error}>
    <FormField size="sm" label="Name">
      <Input aria-label="Name" autoFocus value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} placeholder="e.g. Hero portrait" />
    </FormField>
    <FormField size="sm" label="What it is for">
      <Textarea aria-label="What it is for" rows={3} value={description} maxLength={policies.validation.descriptionChars} onChange={(event) => setDescription(event.target.value)}
        placeholder="Optional: the detail agent reads this, e.g. a fantasy knight; keep the face and the armor." />
    </FormField>
  </ModalForm>
}

/** Creates a session and opens it. */
export function NewDetailSessionDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  return <Modal open={open} onOpenChange={onOpenChange} title="New session" description="A session works on one main picture with any number of named reference pictures, and has its own detail agent.">
    <NewSessionForm onDone={() => onOpenChange(false)} />
  </Modal>
}

function DeleteForm({ sessionId, name, queued, onClose }: { sessionId: string; name: string; queued: number; onClose: () => void }) {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const formId = useId()
  const [typed, setTyped] = useState('')
  const { busy, error, run } = useAction()
  const matches = typed.trim() === name

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!matches) return
    void run(async () => {
      await deleteDetailSession({ data: { sessionId } })
      const page = detailPage(sessionId)
      if (pathname === page) await host.navigation.open(DETAIL_HOME)
      host.tabs.closeUnder(page)
      await queryClient.invalidateQueries({ queryKey: detailSessionsQuery.queryKey })
      onClose()
    })
  }

  return <Modal open onOpenChange={(open) => { if (!open && !busy) onClose() }} title={`Delete ${name}?`} description="Its pictures, history and agent chat go with it.">
    <ModalForm onSubmit={submit} onCancel={onClose} submitLabel="Delete forever" tone="destructive" busy={busy} disabled={!matches} error={error}>
      <p className="text-ui text-muted-foreground">
        Permanently deletes every version, every reference and the agent chat.{queued ? ' Work in progress is stopped.' : ''}
        <span className="mt-2 block font-medium text-foreground">There is no trash. This can't be undone.</span>
      </p>
      <FormField size="sm" label={`Type ${name} to confirm`} htmlFor={`${formId}-name`}>
        <Input id={`${formId}-name`} aria-label="Session name" autoFocus value={typed} onChange={(event) => setTyped(event.target.value)} />
      </FormField>
    </ModalForm>
  </Modal>
}

/** Confirms (the session's name typed) and permanently deletes a session; its work stops first. */
export function DeleteDetailSessionDialog({ sessionId, onClose }: { sessionId: string | null; onClose: () => void }) {
  const sessions = useQuery(detailSessionsQuery)
  const session = sessions.data?.find((item) => item.id === sessionId)
  return sessionId && session ? <DeleteForm key={sessionId} sessionId={sessionId} name={session.name} queued={session.queued} onClose={onClose} /> : null
}

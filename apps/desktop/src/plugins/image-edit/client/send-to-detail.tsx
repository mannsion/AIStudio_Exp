import { useQuery } from '@tanstack/react-query'
import { type FormEvent, useEffect, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Select } from '~/components/ui/select'
import { errorMessage } from '~/lib/format'
import { pictureUrl } from '~/lib/pictures/api'
import { useAction } from '~/lib/hooks/use-action'
import { usePluginHost } from '~/lib/plugins/host/context'
import { type DetailOffer, type DetailTarget, imageDetailCapability } from '~/lib/plugins/capabilities/image-detail'
import { listDetailSessionChoices, sendPicturesToDetail } from '~/plugins/image-edit/client/detail-api'
import { detailPage } from '~/plugins/image-edit/contracts/paths'

/** The thumbnails the popup shows are this many px. */
const THUMB = 96

/** Sends the offered pictures on in one call; the Image server copies each in by its ref (the first makes the session or goes into the chosen one, the rest are references). */
async function sendOffers(offers: DetailOffer[], target: DetailTarget): Promise<string> {
  // only what the server reads goes over (a thumbnail URL is the popup's own)
  const pictures = offers.map((offer) => ({ kind: offer.kind, ref: offer.ref, label: offer.label }))
  return (await sendPicturesToDetail({ data: { pictures, target } })).sessionId
}

/** The popup: a new session (named) or an existing one; the first picture as the main one or all as references. */
function SendToDetailDialog({ offers, onClose }: { offers: DetailOffer[]; onClose: () => void }) {
  const host = usePluginHost()
  const [mode, setMode] = useState<'new' | 'existing'>('new')
  const [name, setName] = useState(offers[0]?.label ?? '')
  const [sessionId, setSessionId] = useState('')
  const [firstAs, setFirstAs] = useState<'main' | 'reference'>('main')
  const { busy, error, run } = useAction()
  const choices = useQuery({ queryKey: ['image-detail-choices'], queryFn: () => listDetailSessionChoices(), enabled: mode === 'existing', gcTime: 0 })
  const sessions = choices.data ?? []
  const chosen = sessionId || sessions[0]?.id || ''
  const ready = mode === 'new' ? name.trim().length > 0 : Boolean(chosen)

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!ready) return
    void run(async () => {
      const target: DetailTarget = { session: mode === 'new' ? { new: name.trim() } : { id: chosen }, firstAs }
      const id = await sendOffers(offers, target)
      onClose()
      await host.navigation.open(detailPage(id))
    })
  }

  return <Modal open onOpenChange={(open) => { if (!open && !busy) onClose() }} title="Send to Detail"
    description={offers.length === 1 ? 'Work on this picture in Image › Edit › Detail.' : `Work on these ${offers.length} pictures in Image › Edit › Detail.`}>
    <ModalForm onSubmit={submit} onCancel={onClose} submitLabel="Send" busy={busy} disabled={!ready} error={error}>
      <ul className="flex flex-wrap gap-2" aria-label="Pictures">
        {offers.map((offer, index) => {
          const url = offer.thumbnailUrl ?? pictureUrl(offer.ref, THUMB)
          return <li key={index} title={offer.label} className="size-16 overflow-hidden rounded border border-border bg-muted/50">
            {url ? <img src={url} alt={offer.label} draggable={false} className="size-full object-contain" /> : <span className="grid size-full place-items-center px-1 text-center text-[10px] text-muted-foreground">{offer.label}</span>}
          </li>
        })}
      </ul>
      <div className="space-y-1.5">
        <Select aria-label="Where" value={mode} disabled={busy} onChange={(event) => setMode(event.target.value as 'new' | 'existing')}>
          <option value="new">New session</option>
          <option value="existing">Add to session</option>
        </Select>
        {mode === 'new'
          ? <Input aria-label="Session name" value={name} disabled={busy} autoFocus onChange={(event) => setName(event.target.value)} />
          : choices.isPending
            ? <LoadingLine what="sessions" />
            : sessions.length
              ? <Select aria-label="Session" value={chosen} disabled={busy} onChange={(event) => setSessionId(event.target.value)}>
                {sessions.map((session) => <option key={session.id} value={session.id}>{session.name}</option>)}
              </Select>
              : choices.error ? <ErrorLine variant="inline" message={errorMessage(choices.error)} /> : <EmptyState variant="inline" title="There are no sessions yet." />}
      </div>
      <Select aria-label="Role" value={firstAs} disabled={busy} onChange={(event) => setFirstAs(event.target.value as 'main' | 'reference')}>
        <option value="main">First picture is the main picture</option>
        <option value="reference">All are references</option>
      </Select>
    </ModalForm>
  </Modal>
}

/** Provides `image-detail@1` while mounted and draws its popup; the Image plugin mounts it once among its contributions. */
export function SendToDetailHost() {
  const host = usePluginHost()
  const [offers, setOffers] = useState<DetailOffer[] | null>(null)
  useEffect(() => host.capabilities.provide(imageDetailCapability, {
    open: (pictures) => { if (pictures.length) setOffers(pictures) },
  }), [host])
  return offers ? <SendToDetailDialog offers={offers} onClose={() => setOffers(null)} /> : null
}

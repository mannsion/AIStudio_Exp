import { useQuery, useQueryClient } from '@tanstack/react-query'
import { type FormEvent, useEffect, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { Input } from '~/components/ui/input'
import { ToggleChip } from '~/components/ui/badge'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import { Textarea } from '~/components/ui/textarea'
import { Modal, ModalForm } from '~/components/ui/modal'
import { pictureUrl } from '~/lib/pictures/api'
import { useAction } from '~/lib/hooks/use-action'
import { usePluginHost } from '~/lib/plugins/host/context'
import { type H3TestOffer, videoH3TestCapability } from '~/lib/plugins/capabilities/video-h3test'
import { usePolicies } from '~/lib/policies/context'
import { H3_LIMITS, H3_SECONDS } from '~/lib/video/h3'
import type { H3RecipeId } from '../scratch/contracts/types'
import { H3_TEST_RECIPES } from '../scratch/domain/recipes'
import { h3testPage } from '../contracts/paths'
import { scratchListQuery, scratchVideoOptionsQuery, sendPicturesToH3Test } from '../scratch/client/api'

/** The thumbnails the popup shows are this many px. */
const THUMB = 96

const LENGTHS = [4, 5, 6, 8, 10, 12, 15]
const SHAPES = ['auto', '16:9', '9:16', '1:1', '4:3', '3:4', '21:9', '3:2', '2:3'] as const

/**
 * The popup: how the pictures go to a new H3Test session and what it does with them. Several pictures make one original video each
 * (or all go into one video as references); one picture may instead be carried on video after video as the instructions say. With
 * Auto on the session drives itself from the moment it opens: Bit writes each prompt and the recipe renders it.
 */
function SendToH3TestDialog({ offers, onClose }: { offers: H3TestOffer[]; onClose: () => void }) {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const policies = usePolicies()
  const many = offers.length > 1
  const [name, setName] = useState(offers[0]?.label ?? '')
  const [layout, setLayout] = useState<'videos' | 'references'>(many ? 'videos' : 'references')
  const [auto, setAuto] = useState(true)
  const [mode, setMode] = useState<'fresh' | 'continue'>('fresh')
  const [instructions, setInstructions] = useState('')
  const [recipe, setRecipe] = useState<H3RecipeId>('fastest')
  const [seconds, setSeconds] = useState<number>(H3_SECONDS.max)
  const [aspect, setAspect] = useState<string>('auto')
  const [loras, setLoras] = useState<string[]>([])
  const options = useQuery(scratchVideoOptionsQuery()).data
  const { busy, error, run } = useAction()
  const tooMany = layout === 'references' && offers.length > H3_LIMITS.pictures
  // a batch is always one original video each; a single video may be carried on
  const oneVideo = layout === 'references' || !many
  const plan = !auto ? 'The session opens ready; you render.'
    : layout === 'videos' && many ? `Auto renders ${offers.length} original videos, one per picture, ${seconds} s each.`
    : mode === 'continue' ? 'Auto renders video 1, then keeps continuing it as your instructions say, until you stop it.'
    : 'Auto renders an original video, then another and another from the same pictures, until you stop it.'

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim() || tooMany) return
    void run(async () => {
      // only what the server reads goes over (a thumbnail URL is the popup's own)
      const { sessionId } = await sendPicturesToH3Test({ data: {
        pictures: offers.map((offer) => ({ ref: offer.ref, label: offer.label })), name: name.trim(),
        options: { layout, auto, mode: oneVideo ? mode : 'fresh', instructions: instructions.trim(), recipe, seconds, aspect, loras: loras.map((lora) => ({ name: lora, strength: null })) },
      } })
      await queryClient.invalidateQueries({ queryKey: scratchListQuery().queryKey })
      onClose()
      await host.navigation.open(h3testPage(sessionId))
    })
  }

  return <Modal open onOpenChange={(open) => { if (!open && !busy) onClose() }} title="Send to H3Test" width="md"
    description={plan}>
    <ModalForm onSubmit={submit} onCancel={onClose} submitLabel={auto ? 'Send and run' : 'Create session'} busy={busy} disabled={!name.trim() || tooMany}
      error={tooMany ? `A shot takes at most ${H3_LIMITS.pictures} reference pictures: one video each, or select fewer.` : error}>
      <ul className="flex max-h-40 flex-wrap gap-2 overflow-y-auto" aria-label="Pictures">
        {offers.map((offer, index) => {
          const url = offer.thumbnailUrl ?? pictureUrl(offer.ref, THUMB)
          return <li key={index} title={offer.label} className="size-16 overflow-hidden rounded border border-border bg-muted/50">
            {url ? <img src={url} alt={offer.label} draggable={false} className="size-full object-contain" /> : <span className="grid size-full place-items-center px-1 text-center text-[10px] text-muted-foreground">{offer.label}</span>}
          </li>
        })}
      </ul>
      <FormField size="sm" label="Name">
        <Input aria-label="Session name" autoFocus value={name} disabled={busy} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} />
      </FormField>
      {many ? <FormField size="sm" label="Pictures go">
        <Select aria-label="Pictures go" value={layout} disabled={busy} onChange={(event) => setLayout(event.target.value as typeof layout)}>
          <option value="videos">One video per picture, as its reference</option>
          <option value="references">All into one video, as references</option>
        </Select>
      </FormField> : null}
      <label className="flex items-center gap-2 text-sm"><Switch checked={auto} disabled={busy} onCheckedChange={setAuto} aria-label="Auto" /><span className="font-medium">Auto</span><span className="text-muted-foreground">Bit writes, the recipe renders, on its own</span></label>
      {auto && oneVideo ? <FormField size="sm" label="Loop">
        <Select aria-label="Loop" value={mode} disabled={busy} onChange={(event) => setMode(event.target.value as typeof mode)}>
          <option value="fresh">An original video every time</option>
          <option value="continue">Continue it, inventing as instructed</option>
        </Select>
      </FormField> : null}
      {auto ? <FormField size="sm" label="Instructions" hint="What to make, what happens, what to keep. Optional.">
        <Textarea aria-label="Instructions" rows={3} value={instructions} disabled={busy} onChange={(event) => setInstructions(event.target.value)}
          placeholder={mode === 'continue' && oneVideo ? 'e.g. she walks into the club, gets pulled onto the dance floor, then chased out the back' : 'e.g. slow cinematic moves, rain and neon sound, one short line each'} />
      </FormField> : null}
      <div className="grid grid-cols-3 gap-2">
        <FormField size="sm" label="Recipe">
          <Select aria-label="Recipe" value={recipe} disabled={busy} onChange={(event) => setRecipe(event.target.value as H3RecipeId)}>
            {H3_TEST_RECIPES.map((one) => <option key={one.id} value={one.id} title={one.hint}>{one.label} · {one.line}</option>)}
          </Select>
        </FormField>
        <FormField size="sm" label="Length">
          <Select aria-label="Length" value={String(seconds)} disabled={busy} onChange={(event) => setSeconds(Number(event.target.value))}>
            {LENGTHS.map((one) => <option key={one} value={one}>{one} s</option>)}
          </Select>
        </FormField>
        <FormField size="sm" label="Shape">
          <Select aria-label="Shape" value={aspect} disabled={busy} onChange={(event) => setAspect(event.target.value)}>
            {SHAPES.map((one) => <option key={one} value={one}>{one === 'auto' ? 'The picture\'s' : one}</option>)}
          </Select>
        </FormField>
      </div>
      {options?.loras.length ? <FormField size="sm" label="LoRAs" hint={loras.length ? `${loras.length} on, each at its page's strength` : 'None: the recipe as it is'}>
        <div className="flex max-h-24 flex-wrap gap-1 overflow-y-auto">
          {options.loras.map((lora) => {
            const on = loras.includes(lora.name)
            return <ToggleChip key={lora.name} active={on} disabled={busy || (!on && loras.length >= 8)} title={lora.name}
              onClick={() => setLoras((had) => on ? had.filter((one) => one !== lora.name) : [...had, lora.name])}>{lora.title || lora.name}</ToggleChip>
          })}
        </div>
      </FormField> : null}
    </ModalForm>
  </Modal>
}

/** Provides `video-h3test@1` while mounted and draws its popup; the Video plugin mounts it once among its contributions. */
export function SendToH3TestHost() {
  const host = usePluginHost()
  const [offers, setOffers] = useState<H3TestOffer[] | null>(null)
  useEffect(() => host.capabilities.provide(videoH3TestCapability, {
    open: (pictures) => { if (pictures.length) setOffers(pictures) },
  }), [host])
  return offers ? <SendToH3TestDialog offers={offers} onClose={() => setOffers(null)} /> : null
}

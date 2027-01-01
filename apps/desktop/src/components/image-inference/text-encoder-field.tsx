import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Download } from 'lucide-react'
import { type ReactNode, useEffect } from 'react'
import { FormField } from '~/components/forms/field'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { Combobox, type ComboboxOption } from '~/components/ui/combobox'
import { resources } from '~/lib/events/resources'
import { textEncoderOffers } from '~/lib/image-inference/api'
import { HIDDEN_BY_NSFW_REASON } from '~/lib/models-policy/policy'
import { formatBytes } from '~/lib/utils'
import { fileName, useImageCatalog } from './pieces'

/**
 * The alternative text encoders the engine offers to download that are not installed yet, one line each: title, size when known,
 * a Download button, and the real percent while it downloads. Once present the file joins the installed list (the catalog is read again).
 */
function TextEncoderOffers({ engineId, installed, onInstalled }: { engineId: string; installed: Set<string>; onInstalled: () => void }) {
  const queryClient = useQueryClient()
  const queryKey = ['text-encoder-offers', engineId]
  const offers = useQuery({
    queryKey, retry: false, meta: { reads: [resources.weightroom] },
    queryFn: () => textEncoderOffers({ data: { engine: engineId } }),
    refetchInterval: (query) => query.state.data?.some((offer) => offer.state === 'downloading' || offer.state === 'waiting') ? 1500 : false,
  })
  const start = useMutation({
    mutationFn: (stage: string) => textEncoderOffers({ data: { engine: engineId, start: stage } }),
    onSuccess: (next) => queryClient.setQueryData(queryKey, next),
  })
  const presentCount = offers.data?.filter((offer) => offer.state === 'present').length ?? 0
  useEffect(() => { if (presentCount > 0) onInstalled() }, [presentCount, onInstalled])
  const open = (offers.data ?? []).filter((offer) => !(offer.state === 'present' && installed.has(offer.file)))
  if (!open.length && !start.error) return null
  return <div className="space-y-1">
    {open.map((offer) => {
      const progress = offer.progress
      const percent = progress?.bytesTotal ? Math.min(100, Math.floor(progress.bytesDone / progress.bytesTotal * 100)) : null
      const busy = offer.state === 'downloading' || offer.state === 'waiting' || offer.state === 'paused'
      return <div key={offer.stage} className="flex items-center gap-2 text-small text-muted-foreground">
        <span className="min-w-0 flex-1 truncate">{offer.title}{progress?.bytesTotal ? ` · ${formatBytes(progress.bytesTotal)}` : ''}</span>
        {busy
          ? <span>{offer.state === 'downloading' ? percent === null ? 'Downloading' : `${percent}%` : offer.state === 'paused' ? 'Paused' : 'Waiting'}</span>
          : <Button type="button" size="xs" variant="outline" disabled={start.isPending} onClick={() => start.mutate(offer.stage)}><Download className="size-3" />{offer.state === 'failed' ? 'Retry' : 'Download'}</Button>}
      </div>
    })}
    <ErrorLine variant="inline" message={start.error?.message} />
  </div>
}

/**
 * The text encoder of one engine choice (engines with a text-encoder role): the engine's own (`''`, the workflow's default file
 * runs) or an installed file that fits the role. There is no standard one to install here: the engine's setup fetches it.
 */
export function TextEncoderField({ id, engineId, value, hidden, mark, onChange }: {
  id: string; engineId: string; value: string | null | undefined; hidden: Set<string>
  mark?: ReactNode
  onChange: (textEncoder: string) => void
}) {
  const catalog = useImageCatalog(engineId)
  const files = catalog.data?.textEncoders ?? []
  const current = value ?? ''
  const refetchCatalog = catalog.refetch
  const options: ComboboxOption[] = [
    { value: '', label: 'Standard (the engine\'s own)', detail: 'default' },
    ...files.map((option): ComboboxOption => ({ value: option.name, label: option.title, group: 'Installed', detail: fileName(option.name) })),
  ]
  if (current && !files.some((option) => option.name === current) && !catalog.isPending) options.push({ value: current, label: fileName(current), group: hidden.has(current) ? HIDDEN_BY_NSFW_REASON : 'Not installed', detail: current })
  if (catalog.isPending) return null

  return <FormField size="sm" label="Text encoder" htmlFor={`${id}-text-encoder`} mark={mark}>
    <Combobox id={`${id}-text-encoder`} aria-label="Text encoder" value={current} options={options}
      placeholder="Standard (the engine's own)" searchPlaceholder="Filter by name or file" emptyText="No text encoder matches"
      onChange={(next) => onChange(next)} />
    <p className="text-small text-muted-foreground">The model that reads the prompt. Standard: the engine's own.</p>
    <TextEncoderOffers engineId={engineId} installed={new Set(files.map((option) => fileName(option.name)))} onInstalled={refetchCatalog} />
    <ErrorLine variant="inline" message={current && hidden.has(current) ? `${HIDDEN_BY_NSFW_REASON}: choose another text encoder.` : null} />
  </FormField>
}

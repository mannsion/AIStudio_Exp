import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Download } from 'lucide-react'
import { type ReactNode, useCallback, useEffect } from 'react'
import { FormField } from '~/components/forms/field'
import { ModelProgressRow } from '~/components/models-gate/model-progress'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { Combobox, type ComboboxOption } from '~/components/ui/combobox'
import { LoadingLine } from '~/components/ui/empty-state'
import { resources } from '~/lib/events/resources'
import { standardVaeStatus } from '~/lib/image-inference/api'
import { HIDDEN_BY_NSFW_REASON } from '~/lib/models-policy/policy'
import { fileName, useImageCatalog } from './pieces'

/** The VAE combobox's value for "the checkpoint's own" (stored as null). */
export const CHECKPOINT_VAE = '@checkpoint'

/**
 * The engine's standard VAE while weightroom does not have it: downloads it at once when one of the engine's models is
 * installed (`auto`, otherwise on request) and shows the progress.
 */
function StandardVaeDownload({ engineId, title, auto, onInstalled }: { engineId: string; title: string; auto: boolean; onInstalled: () => void }) {
  const queryClient = useQueryClient()
  const queryKey = ['standard-vae', engineId]
  const status = useQuery({
    queryKey, retry: false, meta: { reads: [resources.weightroom] },
    queryFn: () => standardVaeStatus({ data: { engine: engineId, start: false } }),
  })
  const start = useMutation({
    mutationFn: () => standardVaeStatus({ data: { engine: engineId, start: true } }),
    onSuccess: (model) => queryClient.setQueryData(queryKey, model),
  })
  const startOnce = start.mutate
  useEffect(() => { if (auto) startOnce() }, [auto, startOnce])
  const model = status.data
  useEffect(() => { if (model?.state === 'present') onInstalled() }, [model?.state, onInstalled])
  const error = start.error ?? status.error
  return <div className="space-y-2 rounded-md border border-border bg-muted/30 px-3 py-2">
    {model ? <ModelProgressRow model={model} /> : <LoadingLine what={`${title} from weightroom`} className="text-small" />}
    {model && (model.state === 'missing' || model.state === 'failed')
      ? <Button type="button" size="xs" variant="outline" disabled={start.isPending} onClick={() => start.mutate()}><Download className="size-3" />Download {title}</Button>
      : null}
    <ErrorLine variant="inline" message={error?.message} />
    {model && model.state !== 'present' ? <p className="text-small text-muted-foreground">Until it is installed, the checkpoint's own VAE is used.</p> : null}
  </div>
}

/**
 * The VAE of one engine choice (engines with a VAE role): the standard one (`''`), the checkpoint's own (null) or an installed
 * one. The standard VAE downloads here when weightroom lacks it (at once when `canDownload`, the engine's models being installed).
 */
export function VaeField({ id, engineId, value, hidden, canDownload, mark, onChange }: {
  id: string; engineId: string; value: string | null; hidden: Set<string>
  /** The engine has an installed model, so its standard VAE may download at once. */
  canDownload: boolean
  mark?: ReactNode
  onChange: (vae: string | null) => void
}) {
  const catalog = useImageCatalog(engineId)
  const data = catalog.data
  const standard = data?.standardVae ?? null
  const vaes = data?.vaes ?? []
  const vaeOptions: ComboboxOption[] = [
    { value: '', label: standard?.title ?? 'Standard VAE', detail: standard?.installed === false ? 'default · downloading' : 'default' },
    { value: CHECKPOINT_VAE, label: 'Checkpoint\'s own VAE', detail: 'baked into the checkpoint' },
    ...vaes.filter((option) => option.name !== standard?.name).map((option) => ({ value: option.name, label: option.title, group: 'Other VAEs', detail: fileName(option.name) })),
  ]
  if (value && value !== standard?.name && !vaes.some((option) => option.name === value) && !catalog.isPending) vaeOptions.push({ value, label: fileName(value), group: hidden.has(value) ? HIDDEN_BY_NSFW_REASON : 'Not installed', detail: value })
  const refetchCatalog = catalog.refetch
  const vaeInstalled = useCallback(() => void refetchCatalog(), [refetchCatalog])
  if (catalog.isPending) return null

  return <FormField size="sm" label="VAE" htmlFor={`${id}-vae`} mark={mark}>
    <Combobox id={`${id}-vae`} aria-label="VAE" value={value === null ? CHECKPOINT_VAE : value === standard?.name ? '' : value} options={vaeOptions}
      placeholder={standard?.title ?? 'Standard VAE'} searchPlaceholder="Filter by name or file" emptyText="No VAE matches"
      onChange={(next) => onChange(next === CHECKPOINT_VAE ? null : next)} />
    {standard && !standard.installed && !data?.error && value === ''
      ? <StandardVaeDownload engineId={engineId} title={standard.title} auto={canDownload} onInstalled={vaeInstalled} />
      : null}
    <ErrorLine variant="inline" message={value && hidden.has(value) ? `${HIDDEN_BY_NSFW_REASON}: choose another VAE.` : null} />
  </FormField>
}

import { resources } from '~/lib/events/resources'
import { useQuery } from '@tanstack/react-query'
import { RefreshCw } from 'lucide-react'
import { Combobox } from '~/components/ui/combobox'
import { Select } from '~/components/ui/select'
import { appSettingsQuery, type AppSettings } from '~/lib/app-settings'
import { customProviderEntry, effectiveProvider, effectiveProviders, effectiveProviderSettings, listProviderModels } from '~/lib/providers'
import { useCatalog } from '~/lib/catalog/context'
import { usePolicies } from '~/lib/policies/context'
import { APP_SCOPE } from '~/lib/query-scope'
import { cn } from '~/lib/utils'

/**
 * Provider and model choice for agents. The provider list shows the providers
 * turned on in Settings › AI Providers (a saved choice that has since been
 * turned off stays visible, marked; callers on the AI Providers page pass
 * `showDisabled` so every configured provider can be picked directly). The model
 * is one combobox: it lists what the provider reports (through the AI proxy) and
 * also takes any typed ID.
 */
export function ProviderSelect({
  id,
  value,
  onChange,
  enabled,
  showDisabled = false,
  settings: settingsOverride,
  emptyLabel = '(none)',
  className,
  containerClassName,
  disabled,
}: {
  id?: string
  value: string
  onChange: (value: string) => void
  /** Which providers are on; without it every provider is listed. */
  enabled?: (providerId: string) => boolean
  /** Include disabled providers (marked "(turned off)") instead of hiding them. */
  showDisabled?: boolean
  /** Optional draft settings from an enclosing SettingsForm (defaults to saved app settings). */
  settings?: Pick<AppSettings, 'customProviders'>
  emptyLabel?: string
  className?: string
  containerClassName?: string
  disabled?: boolean
}) {
  const catalog = useCatalog()
  // the endpoints the user added stand beside the shipped providers
  const savedSettings = useQuery(appSettingsQuery).data
  const activeSettings = settingsOverride ?? savedSettings
  const shown = effectiveProviders(catalog, activeSettings).filter((provider) => showDisabled || !enabled || enabled(provider.id) || provider.id === value)
  return (
    <Select id={id} aria-label="Provider" value={value} disabled={disabled} className={className} containerClassName={containerClassName} onChange={(event) => onChange(event.target.value)}>
      <option value="">{emptyLabel}</option>
      {shown.map((provider) => (
        <option key={provider.id} value={provider.id}>
          {provider.label}{enabled && !enabled(provider.id) ? ' (turned off)' : ''}
        </option>
      ))}
    </Select>
  )
}

export function ModelPicker({
  provider,
  model,
  onChange,
  compact = false,
  disabled,
}: {
  provider: string
  model: string
  onChange: (model: string) => void
  /** One line for a settings tree: the status goes into the reload button's tooltip. */
  compact?: boolean
  disabled?: boolean
}) {
  const catalog = useCatalog()
  const policies = usePolicies()
  const settings = useQuery(appSettingsQuery).data
  const providerDef = provider ? effectiveProvider(provider, catalog, settings) : undefined
  const providerSettings = provider ? effectiveProviderSettings(provider, settings) : undefined
  const custom = provider ? customProviderEntry(provider, settings) : undefined
  const models = useQuery({
    queryKey: ['provider-models', provider, providerSettings?.enabled ?? false, providerSettings?.baseUrl ?? providerDef?.defaultBaseUrl ?? '', custom?.models ?? '', custom?.modelIds.join('\n') ?? ''],
    meta: { ...APP_SCOPE, reads: [resources.settings('global', 'app/settings')] },
    queryFn: () => listProviderModels({ data: { provider } }),
    enabled: Boolean(provider),
    staleTime: policies.requests.providerRefreshMs,
    retry: false,
  })

  if (!provider) return compact
    ? <div className="flex h-8 min-w-0 flex-1 items-center text-small text-muted-foreground">Choose a provider first.</div>
    : <p className="text-small text-muted-foreground">Choose a provider first.</p>

  const result = models.data
  const listed = (result?.ok ? result.models : providerDef?.fallbackModelIds.map((id) => ({ id, label: id, detail: 'Configured model identifier' })) ?? []).slice(0, policies.models.listLimit)
  const options = [
    ...(model && !listed.some((item) => item.id === model) ? [{ value: model, label: model, detail: listed.length ? 'not in the list' : undefined }] : []),
    ...listed.map((item) => ({ value: item.id, label: item.label, ...(item.detail ? { detail: item.detail } : {}) })),
  ]
  const gone = Boolean(result?.ok && result.models.length && model && !result.models.some((item) => item.id === model))
  const status = models.isFetching
    ? 'Loading models…'
    : gone
      ? `${model} is not on ${providerDef?.label ?? provider} any more. Pick a listed model.`
      : result?.ok
      ? `${listed.length} ${listed.length === 1 ? 'model' : 'models'} from ${providerDef?.label ?? provider}. Pick one or type an ID.`
      : `Couldn't list models${result?.error ? ` (${result.error})` : ''}. Type a model ID.`

  const reload = <button type="button" className="grid size-8 shrink-0 place-items-center rounded text-muted-foreground hover:text-foreground disabled:opacity-50" aria-label="Reload the model list" title={compact ? `${status} Reload the list.` : 'Reload the model list'}
    disabled={models.isFetching} onClick={() => void models.refetch()}>
    <RefreshCw className={models.isFetching ? 'size-3 animate-spin' : 'size-3'} />
  </button>
  if (compact) return <div className="flex min-w-0 flex-1 items-center gap-1.5">
    <Combobox allowCustom value={model} onChange={onChange} options={options} disabled={disabled} aria-label="Model"
      placeholder="Choose or type a model ID…" searchPlaceholder="Search, or type a model ID…" emptyText={models.isFetching ? 'Loading models…' : 'Type a model ID to use it.'}
      className={cn('h-8 px-2 text-small', ((result && !result.ok) || gone) && !models.isFetching && 'border-destructive/60')} />
    {(!result?.ok || listed.length === 0) ? reload : null}
  </div>
  return (
    <div className="space-y-1">
      <Combobox
        allowCustom
        value={model}
        onChange={onChange}
        options={options}
        placeholder="Choose or type a model ID…"
        searchPlaceholder="Search, or type a model ID…"
        emptyText={models.isFetching ? 'Loading models…' : 'Type a model ID to use it.'}
        className={gone && !models.isFetching ? 'border-destructive/60' : undefined}
      />
      <p className="flex items-start gap-1.5 text-small text-muted-foreground">
        <span className={((result && !result.ok) || gone) && !models.isFetching ? 'text-destructive' : undefined}>{status}</span>
        <span className="ml-auto">{reload}</span>
      </p>
    </div>
  )
}

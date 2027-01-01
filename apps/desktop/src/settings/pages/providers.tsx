import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useServerFn } from '@tanstack/react-start'
import { ChevronDown, Loader2, Plug, Plus, RefreshCw, Sparkles, Star, Trash2 } from 'lucide-react'
import { type ReactNode, useEffect, useState } from 'react'
import { EffortSelect, ModelFacts, SpeedSelect, useModelTuning } from '~/components/agents/tuning-fields'
import { ModelPicker, ProviderSelect } from '~/components/model-picker'
import { SettingsForm, useSettingsForm } from '~/components/settings/settings-form'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '~/components/ui/collapsible'
import { Switch } from '~/components/ui/switch'
import { applyDefaultModelToAll, type CustomProviderEntry, type JudgeSettingsEntry, type ProviderSettingsEntry, type SoundSettingsEntry } from '~/lib/app-settings'
import type { DecisionProviderDefinition, SoundProviderDefinition } from '~/lib/providers/types'
import {
  customProviderDefinition,
  effectiveProvider,
  effectiveProviderSettings,
  listProviderModels,
  testJudgeConnection,
  testSoundConnection,
  testProviderConnection,
  type ListModelsResult,
  type ProviderDefinition,
  type ProviderModel,
} from '~/lib/providers'
import { formatContextLength } from '~/lib/openai-chat'
import { CredentialInput } from '~/components/credentials/credential-input'
import { FormField } from '~/components/forms/field'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { secretStatusQuery, type SecretStatus } from '~/lib/secrets'
import { cn } from '~/lib/utils'
import { signInStatusText, useSignInStatus } from '~/components/providers/provider-sign-in'
import { ProviderConnectionFields, ProviderConcurrencyFields, type ProviderTestResult } from '~/components/providers/provider-fields'
import { providerSignInApi } from '~/hooks/use-provider-sign-in'
import { useCatalog } from '~/lib/catalog/context'
import { usePolicies } from '~/lib/policies/context'

export function ProvidersPage() {
  const [pickedProvider, setPickedProvider] = useState('')
  const [openCards, setOpenCards] = useState<Record<string, boolean>>({})
  const setCardOpen = (id: string, value: boolean) => setOpenCards((prev) => ({ ...prev, [id]: value }))
  return (
    <SettingsForm
      title="AI Providers"
      description="Connect model providers, set a default model for all agents, and manage local gateways."
    >
      <DefaultAiSection
        pickedProvider={pickedProvider}
        onPickProvider={setPickedProvider}
        onOpenProvider={(id) => setCardOpen(id, true)}
      />
      <ProviderGroups
        open={openCards}
        onOpenChange={setCardOpen}
        onPickDefaultProvider={setPickedProvider}
      />
      <CustomProviders
        open={openCards}
        onOpenChange={setCardOpen}
        onPickDefaultProvider={setPickedProvider}
      />
      <Judges />
      <Sound />
    </SettingsForm>
  )
}

const LOCAL_GATEWAY_IDS = new Set(['llm-gate'])

/** Default provider/model inherited by every unconfigured agent, with one-click fleet reset. */
function DefaultAiSection({
  pickedProvider,
  onPickProvider,
  onOpenProvider,
}: {
  pickedProvider: string
  onPickProvider: (provider: string) => void
  onOpenProvider: (provider: string) => void
}) {
  const catalog = useCatalog()
  const { settings, saved, status, update, save, secretDrafts, clearedSecrets } = useSettingsForm()
  const defaultModel = settings.defaultModel ?? null
  const [includeJudge, setIncludeJudge] = useState(true)
  const [appliedNotice, setAppliedNotice] = useState<string | null>(null)
  const saving = status === 'saving'

  const provider = defaultModel?.provider ?? pickedProvider
  const model = defaultModel?.model ?? ''
  const tuning = useModelTuning(provider, model)

  useEffect(() => {
    if (defaultModel?.provider && defaultModel.provider !== pickedProvider) onPickProvider(defaultModel.provider)
  }, [defaultModel?.provider, pickedProvider, onPickProvider])

  const selectedDef = provider ? effectiveProvider(provider, catalog, settings) : undefined
  const draftEntry = provider ? effectiveProviderSettings(provider, settings) : undefined
  const savedEntry = provider ? effectiveProviderSettings(provider, saved) : undefined
  const credentialId = selectedDef?.secretId
  const unsavedConnection = Boolean(
    provider && (
      !savedEntry?.enabled
      || draftEntry?.baseUrl !== savedEntry.baseUrl
      || draftEntry?.auth !== savedEntry.auth
      || (credentialId && (Boolean(secretDrafts[credentialId]?.trim()) || Boolean(clearedSecrets[credentialId])))
    ),
  )

  const enableProviderIn = (prev: typeof settings, id: string): typeof settings => {
    if (Object.hasOwn(prev.providers, id)) {
      return { ...prev, providers: { ...prev.providers, [id]: { ...prev.providers[id]!, enabled: true } } }
    }
    if (prev.customProviders?.some((entry) => entry.id === id)) {
      return { ...prev, customProviders: prev.customProviders.map((entry) => entry.id === id ? { ...entry, enabled: true } : entry) }
    }
    return prev
  }

  const enableSelectedProvider = async () => {
    if (!provider) return
    onOpenProvider(provider)
    await save(enableProviderIn(settings, provider))
  }

  const profileAgents = catalog.agentProfiles.map((profile) => ({
    id: profile.id,
    name: profile.name,
    choice: settings.agents[profile.id],
  }))
  const proxyAgents = catalog.proxyAgents.map((agent) => ({
    id: agent.id,
    name: agent.name,
    choice: settings.proxyAgents[agent.id],
  }))
  const allAgents = [...profileAgents, ...proxyAgents]
  const overridden = allAgents.filter((item) => Boolean(item.choice?.provider))
  const followingCount = allAgents.length - overridden.length
  const defaultProviderLabel = defaultModel ? effectiveProvider(defaultModel.provider, catalog, settings)?.label ?? defaultModel.provider : ''
  const judgeLabel = settings.judge
    ? `${effectiveProvider(settings.judge.provider, catalog, settings)?.label ?? settings.judge.provider} · ${settings.judge.model}`
    : 'Off'

  const setDefault = async (next: typeof defaultModel) => {
    setAppliedNotice(null)
    const updated: typeof settings = {
      ...(next ? enableProviderIn(settings, next.provider) : settings),
      defaultModel: next,
    }
    await save(updated)
  }

  const handleApplyAll = async () => {
    if (!defaultModel?.provider || !defaultModel.model) return
    const next = applyDefaultModelToAll(enableProviderIn(settings, defaultModel.provider), { includeJudge })
    const persisted = await save(next)
    if (persisted) {
      setAppliedNotice(`Saved · all ${allAgents.length} agents now use ${defaultProviderLabel} · ${defaultModel.model}${includeJudge ? ' (including Picture judge)' : ''}.`)
    }
  }

  const handleClear = async () => {
    onPickProvider('')
    setAppliedNotice(null)
    await save({ ...settings, defaultModel: null })
  }

  return (
    <div id="default-ai-section" className="rounded-lg border border-primary/30 bg-primary/5 p-4 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <Sparkles className="size-4 text-primary" />
            <h3 className="text-ui font-semibold text-foreground">Default AI</h3>
            {defaultModel ? <Badge tone="accent" shape="pill" className="font-mono text-[11px]">{defaultProviderLabel} · {defaultModel.model}</Badge> : null}
          </div>
          <p className="mt-1 text-small text-muted-foreground">
            Agents with no custom override automatically inherit this provider and model.
          </p>
        </div>
        {defaultModel ? (
          <Button type="button" variant="ghost" size="sm" disabled={saving} onClick={() => void handleClear()}>Clear default</Button>
        ) : null}
      </div>

      <div className="grid gap-4 @md/settings:grid-cols-2">
        <FormField label="Default provider" htmlFor="default-ai-provider">
          <ProviderSelect
            id="default-ai-provider"
            value={provider}
            showDisabled
            settings={settings}
            enabled={(id) => Boolean(effectiveProviderSettings(id, settings)?.enabled)}
            onChange={(next) => {
              onPickProvider(next)
              setAppliedNotice(null)
              if (!next) void setDefault(null)
              else if (defaultModel && defaultModel.provider !== next) update((prev) => ({ ...prev, defaultModel: null }))
            }}
          />
        </FormField>
        <FormField label="Default model">
          {!provider ? (
            <p className="flex h-9 items-center text-small text-muted-foreground">Pick a provider first.</p>
          ) : !draftEntry?.enabled ? (
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <p className="text-small text-muted-foreground">{selectedDef?.label ?? provider} is turned off.</p>
              <Button type="button" variant="outline" size="sm" disabled={saving} onClick={() => void enableSelectedProvider()}>
                {saving ? <Loader2 className="size-3.5 animate-spin" /> : null}Enable {selectedDef?.label ?? provider}
              </Button>
            </div>
          ) : unsavedConnection ? (
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <p className="text-small text-muted-foreground">Save connection changes to list models from {selectedDef?.label ?? provider}.</p>
              <Button type="button" variant="outline" size="sm" disabled={saving} onClick={() => void save()}>
                {saving ? <Loader2 className="size-3.5 animate-spin" /> : null}Save & connect
              </Button>
            </div>
          ) : (
            <ModelPicker provider={provider} model={model} onChange={(next) => void setDefault(next ? { provider, model: next } : null)} />
          )}
        </FormField>
        {defaultModel && tuning?.thinks ? (
          <FormField label="Default think level" htmlFor="default-ai-effort">
            <EffortSelect id="default-ai-effort" info={tuning} value={defaultModel.effort} onChange={(effort) => void setDefault({ ...defaultModel, effort })} />
          </FormField>
        ) : null}
        {defaultModel && tuning?.speeds.length ? (
          <FormField label="Default speed" htmlFor="default-ai-speed">
            <SpeedSelect id="default-ai-speed" info={tuning} value={defaultModel.speed} onChange={(speed) => void setDefault({ ...defaultModel, speed })} />
          </FormField>
        ) : null}
      </div>

      {defaultModel && tuning ? <ModelFacts info={tuning} /> : null}
      {provider && !defaultModel && draftEntry?.enabled && !unsavedConnection ? (
        <p className="text-small text-amber-700 dark:text-amber-400">
          Pick a default model above to activate Default AI for all agents.
        </p>
      ) : null}

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border/60 pt-3">
        <div className="min-w-0 space-y-1 text-small text-muted-foreground">
          <p>
            <span className="font-medium text-foreground">{followingCount}</span> of {allAgents.length} agents follow default
            {overridden.length > 0 ? ` · ${overridden.length} overridden (${overridden.map((item) => item.name).join(', ')})` : ''}
            {' · '}Picture judge: {judgeLabel}
          </p>
          <label className="inline-flex items-center gap-2 text-small text-foreground">
            <input
              type="checkbox"
              className="accent-primary"
              checked={includeJudge}
              disabled={!defaultModel}
              onChange={(event) => setIncludeJudge(event.target.checked)}
            />
            Also set Picture judge
            {defaultModel && tuning?.vision === false ? <span className="text-muted-foreground">(this model does not report vision support)</span> : null}
          </label>
          {appliedNotice ? <p className="text-emerald-600 dark:text-emerald-400">{appliedNotice}</p> : null}
        </div>
        <Button type="button" size="sm" disabled={!defaultModel || saving} onClick={() => void handleApplyAll()}>
          {saving ? <Loader2 className="size-3.5 animate-spin" /> : null}Apply to all agents
        </Button>
      </div>
    </div>
  )
}

/** A heading over one group of cards, with a line saying what the group is for. */
function GroupHeading({ title, hint, action }: { title: string; hint: string; action?: ReactNode }) {
  return <div className="flex items-end justify-between gap-3 pt-2">
    <div className="min-w-0">
      <h3 className="text-ui font-semibold text-foreground">{title}</h3>
      <p className="text-small text-muted-foreground">{hint}</p>
    </div>
    {action}
  </div>
}

function ProviderGroups({
  open,
  onOpenChange,
  onPickDefaultProvider,
}: {
  open: Record<string, boolean>
  onOpenChange: (id: string, value: boolean) => void
  onPickDefaultProvider: (provider: string) => void
}) {
  const { providers } = useCatalog()
  const { settings } = useSettingsForm()
  const { data: statuses } = useQuery(
    secretStatusQuery(providers.map((def) => def.secretId)),
  )

  const localGateways = providers.filter((def) => LOCAL_GATEWAY_IDS.has(def.id))
  const cloudProviders = providers.filter((def) => !LOCAL_GATEWAY_IDS.has(def.id))

  const renderCard = (def: ProviderDefinition) => {
    const entry = settings.providers[def.id]
    const isOpen = open[def.id] ?? (entry.enabled || def.id === 'llm-gate')
    return (
      <ProviderCard
        key={def.id}
        def={def}
        entry={entry}
        status={statuses?.[def.secretId]}
        isOpen={isOpen}
        onOpenChange={(value) => onOpenChange(def.id, value)}
        onPickDefaultProvider={onPickDefaultProvider}
      />
    )
  }

  return (
    <div className="flex flex-col gap-4">
      {localGateways.length > 0 ? (
        <div className="flex flex-col gap-3">
          <GroupHeading title="Home Lab & Local Gateways" hint="Pooled local llama-swap models with per-model context, capability, and concurrency discovery." />
          {localGateways.map(renderCard)}
        </div>
      ) : null}
      <div className="flex flex-col gap-3">
        <GroupHeading title="Cloud Providers" hint="Hosted APIs or account sign-ins." />
        {cloudProviders.map(renderCard)}
      </div>
    </div>
  )
}

/** A slug from what the user typed, so the id is theirs to read and can never collide with a shipped provider's. */
function slugOf(label: string, taken: readonly string[]): string {
  const slug = label.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '')
  const base = `custom-${slug || 'endpoint'}`.slice(0, 44).replace(/-+$/, '')
  let id = base
  for (let n = 2; taken.includes(id); n++) id = `${base}-${n}`.slice(0, 44)
  return id
}

/**
 * The endpoints the user added: any server speaking the OpenAI or Anthropic API (llama.cpp, vLLM, LM Studio, or
 * a hosted gateway). Each one becomes a provider everywhere in the app — agent pickers, the picture judge, Conductor — so
 * there is nothing else to wire up.
 */
function CustomProviders({
  open,
  onOpenChange,
  onPickDefaultProvider,
}: {
  open: Record<string, boolean>
  onOpenChange: (id: string, value: boolean) => void
  onPickDefaultProvider: (provider: string) => void
}) {
  const { settings, update, setSecretDraft, setSecretCleared } = useSettingsForm()
  const entries = settings.customProviders ?? []
  const ids = entries.map((entry) => entry.id)
  const { data: statuses } = useQuery(secretStatusQuery(ids.map((id) => `providers.${id}.apiKey`)))
  const policies = usePolicies()

  const setEntries = (next: CustomProviderEntry[]) => update((prev) => ({ ...prev, customProviders: next }))
  const add = () => {
    const id = slugOf('endpoint', ids)
    setEntries([...entries, {
      id, label: 'New endpoint', baseUrl: '', runtimeApi: 'openai-completions', apiKey: 'optional', models: 'listing', modelIds: [],
      enabled: false, parallel: true, maxParallel: Math.min(4, policies.validation.providerParallel.max),
    }])
    onOpenChange(id, true)
  }
  const remove = (id: string) => {
    setSecretDraft(`providers.${id}.apiKey`, '')
    setSecretCleared(`providers.${id}.apiKey`, false)
    update((prev) => {
      const clear = <T extends { provider: string; model: string }>(map: Record<string, T>) =>
        Object.fromEntries(Object.entries(map).map(([key, item]) => [key, item.provider === id ? { ...item, provider: '', model: '' } : item]))
      return {
        ...prev,
        customProviders: (prev.customProviders ?? []).filter((one) => one.id !== id),
        agents: clear(prev.agents),
        proxyAgents: clear(prev.proxyAgents),
        judge: prev.judge?.provider === id ? null : prev.judge,
        defaultModel: prev.defaultModel?.provider === id ? null : prev.defaultModel,
      }
    })
  }

  return <div className="flex flex-col gap-3">
    <GroupHeading title="Your own endpoints" hint="Any server speaking the OpenAI or Anthropic API. Each one works everywhere a provider does."
      action={<Button type="button" variant="outline" size="sm" onClick={add}><Plus className="size-3.5" />Add an endpoint</Button>} />
    {entries.length === 0
      ? <p className="rounded-lg border border-dashed border-border px-4 py-6 text-center text-small text-muted-foreground">
        Nothing added. An endpoint needs an address like <span className="font-mono">http://10.0.0.5:8000/v1</span> (OpenAI) or <span className="font-mono">http://10.0.0.5:8000</span> (Anthropic).
      </p>
      : entries.map((entry, index) => <CustomProviderCard key={entry.id} entry={entry}
        status={statuses?.[`providers.${entry.id}.apiKey`]}
        isOpen={open[entry.id] ?? !entry.baseUrl}
        onOpenChange={(value) => onOpenChange(entry.id, value)}
        onChange={(patch) => setEntries(entries.map((one, at) => at === index ? { ...one, ...patch } : one))}
        onPickDefaultProvider={onPickDefaultProvider}
        onRemove={() => remove(entry.id)} />)}
  </div>
}

function cleanContexts(map: Record<string, number> | undefined): Record<string, number> | undefined {
  if (!map) return undefined
  const entries = Object.entries(map).filter(([key, value]) => key.length > 0 && Number.isInteger(value) && value > 0)
  return entries.length ? Object.fromEntries(entries) : undefined
}

function TypedModelRow({ modelId, context, existing, onRename, onContext, onRemove }: {
  modelId: string
  context: number | null
  existing: readonly string[]
  onRename: (next: string) => void
  onContext: (value: number | null) => void
  onRemove: () => void
}) {
  const [draft, setDraft] = useState(modelId)
  useEffect(() => { setDraft(modelId) }, [modelId])
  const commit = () => {
    const trimmed = draft.trim()
    if (!trimmed || trimmed === modelId || existing.includes(trimmed)) { setDraft(modelId); return }
    onRename(trimmed)
  }
  return <div className="flex items-center gap-2">
    <Input value={draft} aria-label="Model id" className="min-w-0 flex-1 font-mono"
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === 'Enter') { event.preventDefault(); event.currentTarget.blur() }
        else if (event.key === 'Escape') { setDraft(modelId); event.currentTarget.blur() }
      }} />
    <NumberBox allowEmpty integer min={1024} max={10_000_000} value={context} placeholder="auto" unit="tok"
      ariaLabel={`Context window for ${modelId}`} className="h-8 w-28" onCommit={onContext} />
    <Button type="button" variant="ghost" size="icon-sm" aria-label={`Remove ${modelId}`} onClick={onRemove}>
      <Trash2 className="size-3.5 text-muted-foreground" />
    </Button>
  </div>
}

function TypedModelsEditor({ entry, onChange }: {
  entry: CustomProviderEntry
  onChange: (patch: Partial<CustomProviderEntry>) => void
}) {
  const [newId, setNewId] = useState('')
  const [newContext, setNewContext] = useState<number | null>(null)
  const trimmedNew = newId.trim()
  const duplicate = Boolean(trimmedNew && entry.modelIds.includes(trimmedNew))

  const addModel = () => {
    if (!trimmedNew || duplicate) return
    const nextContexts = newContext !== null ? { ...(entry.modelContexts ?? {}), [trimmedNew]: newContext } : entry.modelContexts
    onChange({ modelIds: [...entry.modelIds, trimmedNew], modelContexts: cleanContexts(nextContexts) })
    setNewId('')
    setNewContext(null)
  }

  const renameModel = (at: number, next: string) => {
    const prev = entry.modelIds[at]
    if (!prev || prev === next) return
    const nextIds = entry.modelIds.map((id, index) => index === at ? next : id)
    const nextContexts = entry.modelContexts ? { ...entry.modelContexts } : undefined
    if (nextContexts && Object.hasOwn(nextContexts, prev)) {
      nextContexts[next] = nextContexts[prev]!
      delete nextContexts[prev]
    }
    onChange({ modelIds: nextIds, modelContexts: cleanContexts(nextContexts) })
  }

  const setContext = (modelId: string, value: number | null) => {
    const nextContexts = { ...(entry.modelContexts ?? {}) }
    if (value === null) delete nextContexts[modelId]
    else nextContexts[modelId] = value
    onChange({ modelContexts: cleanContexts(nextContexts) })
  }

  const removeModel = (at: number) => {
    const prev = entry.modelIds[at]
    const nextIds = entry.modelIds.filter((_, index) => index !== at)
    const nextContexts = entry.modelContexts ? { ...entry.modelContexts } : undefined
    if (nextContexts && prev) delete nextContexts[prev]
    onChange({ modelIds: nextIds, modelContexts: cleanContexts(nextContexts) })
  }

  return <FormField label="Models" hint="Exact model IDs as the server names them, with optional context window in tokens." className="@md/settings:col-span-2">
    <div className="space-y-2">
      {entry.modelIds.map((id, index) => <TypedModelRow key={`${index}:${id}`} modelId={id}
        context={entry.modelContexts?.[id] ?? null}
        existing={entry.modelIds}
        onRename={(next) => renameModel(index, next)}
        onContext={(value) => setContext(id, value)}
        onRemove={() => removeModel(index)} />)}
      <div className="flex items-center gap-2">
        <Input value={newId} aria-label="New model id" placeholder="Add model ID…" className="min-w-0 flex-1 font-mono"
          onChange={(event) => setNewId(event.target.value)}
          onKeyDown={(event) => { if (event.key === 'Enter') { event.preventDefault(); addModel() } }} />
        <NumberBox allowEmpty integer min={1024} max={10_000_000} value={newContext} placeholder="ctx (opt.)" unit="tok"
          ariaLabel="New model context window" className="h-8 w-28" onCommit={setNewContext} />
        <Button type="button" variant="outline" size="sm" disabled={!trimmedNew || duplicate} onClick={addModel}>
          <Plus className="size-3.5" />Add
        </Button>
      </div>
    </div>
  </FormField>
}

function CustomProviderCard({ entry, status, isOpen, onOpenChange, onChange, onPickDefaultProvider, onRemove }: {
  entry: CustomProviderEntry
  status: SecretStatus | undefined
  isOpen: boolean
  onOpenChange: (open: boolean) => void
  onChange: (patch: Partial<CustomProviderEntry>) => void
  onPickDefaultProvider: (provider: string) => void
  onRemove: () => void
}) {
  const { saved, settings, update, save, secretDrafts, setSecretDraft, clearedSecrets, setSecretCleared } = useSettingsForm()
  const policies = usePolicies()
  const isDefault = settings.defaultModel?.provider === entry.id
  const credentialId = `providers.${entry.id}.apiKey`
  const definition = customProviderDefinition(entry)
  const bounds = policies.validation.providerParallel
  const test = useServerFn(testProviderConnection)
  const [result, setResult] = useState<ProviderTestResult | null>(null)
  const [testing, setTesting] = useState(false)
  const savedEntry = saved.customProviders?.find((one) => one.id === entry.id)
  const connection = (item: CustomProviderEntry | undefined) =>
    JSON.stringify([item?.enabled, item?.baseUrl, item?.runtimeApi, item?.apiKey, item?.models, item?.modelIds])
  const unsaved = connection(entry) !== connection(savedEntry) || Boolean(secretDrafts[credentialId]?.trim()) || Boolean(clearedSecrets[credentialId])
  const testBlocked = !savedEntry?.enabled
    ? entry.enabled ? `Save to test ${entry.label || 'this endpoint'}.` : `Turn ${entry.label || 'this endpoint'} on and save to test it.`
    : unsaved ? 'Save your changes to test them.' : null
  const savedConnection = `${connection(savedEntry)}${status?.preview ?? ''}${status?.set ?? ''}`
  useEffect(() => { setResult(null) }, [savedConnection])

  async function runTest() {
    setTesting(true)
    try {
      const res = await test({ data: { provider: entry.id } })
      const poolSuffix = res.ok && res.poolSize !== undefined ? ` · ${res.poolSize} ${res.poolSize === 1 ? 'backend' : 'backends'}` : ''
      setResult(res.ok ? { ok: true, message: `Connected · ${res.models} ${res.models === 1 ? 'model' : 'models'} available${poolSuffix}` } : { ok: false, message: res.error })
    } catch (cause) {
      setResult({ ok: false, message: cause instanceof Error ? cause.message : 'The test request failed.' })
    } finally {
      setTesting(false)
    }
  }

  const anthropic = entry.runtimeApi === 'anthropic-messages'

  return <Collapsible open={isOpen} onOpenChange={onOpenChange} className="flex w-full flex-col overflow-hidden rounded-lg border border-border bg-card">
    <div className="flex items-center gap-3 px-4 py-3">
      <CollapsibleTrigger asChild>
        <button type="button" aria-expanded={isOpen} className="flex min-w-0 flex-1 items-center gap-2.5 text-left">
          <ChevronDown className={cn('size-4 shrink-0 text-muted-foreground transition-transform', isOpen && 'rotate-180')} />
          <span className="min-w-0">
            <span className="flex items-center gap-2">
              <span className="truncate text-ui font-semibold text-card-foreground">{entry.label || 'Untitled endpoint'}</span>
              {isDefault ? <Badge tone="accent" shape="pill" className="shrink-0">Default</Badge> : null}
            </span>
            <span className="block truncate font-mono text-small text-muted-foreground">
              {entry.baseUrl || 'no address yet'} · {status ? status.set ? `stored · ${status.preview}` : entry.apiKey === 'optional' ? 'no key' : 'not set' : 'checking…'}
            </span>
          </span>
        </button>
      </CollapsibleTrigger>
      {entry.enabled && !isDefault ? (
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="shrink-0"
          onClick={() => {
            onPickDefaultProvider(entry.id)
            const model = entry.modelIds[0]
            if (model) void save({ ...settings, defaultModel: { provider: entry.id, model } })
            else update((prev) => ({ ...prev, defaultModel: null }))
            document.getElementById('default-ai-section')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
          }}
        >
          <Star className="size-3" />Set as default
        </Button>
      ) : null}
      <Switch aria-label={`Enable ${entry.label}`} checked={entry.enabled} onCheckedChange={(value) => onChange({ enabled: value })} />
    </div>
    <CollapsibleContent className="border-t border-border">
      <div className="space-y-6 p-4">
        <div className="grid gap-4 @md/settings:grid-cols-2">
          <FormField label="Name" hint="What this server is called in the pickers.">
            <Input value={entry.label} onChange={(event) => onChange({ label: event.target.value })} placeholder="LM Studio / vLLM" />
          </FormField>
          <FormField label="Address" hint={anthropic ? 'Server root (Conductor sends /v1/messages and /v1/models).' : 'Its OpenAI-compatible base URL, ending in /v1.'}>
            <Input value={entry.baseUrl} onChange={(event) => onChange({ baseUrl: event.target.value.trim() })} placeholder={anthropic ? 'http://10.0.0.5:8000' : 'http://10.0.0.5:8000/v1'} className="font-mono" />
          </FormField>
          <FormField label="API" hint="Chat completions suits most OpenAI servers; Messages uses Anthropic /v1/messages.">
            <Select aria-label="API" value={entry.runtimeApi} onChange={(event) => onChange({ runtimeApi: event.target.value as CustomProviderEntry['runtimeApi'] })}>
              <option value="openai-completions">OpenAI · Chat completions</option>
              <option value="openai-responses">OpenAI · Responses</option>
              <option value="anthropic-messages">Anthropic · Messages</option>
            </Select>
          </FormField>
          <FormField label="API key" hint="Whether this server needs one.">
            <Select aria-label="API key" value={entry.apiKey} onChange={(event) => onChange({ apiKey: event.target.value as CustomProviderEntry['apiKey'] })}>
              <option value="optional">Optional</option>
              <option value="required">Required</option>
            </Select>
          </FormField>
          <FormField label="Models" hint="Ask the server, or list them yourself.">
            <Select aria-label="Models" value={entry.models} onChange={(event) => onChange({ models: event.target.value as CustomProviderEntry['models'] })}>
              <option value="listing">Ask the server</option>
              <option value="typed">The ones I list</option>
            </Select>
          </FormField>
          <FormField label="Takes pictures" hint="For a server whose listing does not say.">
            <Select aria-label="Takes pictures" value={entry.images ?? 'auto'} onChange={(event) => onChange({ images: event.target.value as 'auto' | 'yes' | 'no' })}>
              <option value="auto">Automatic</option>
              <option value="yes">Yes</option>
              <option value="no">No</option>
            </Select>
          </FormField>
          <FormField label="Reasoning models" hint="Expose reasoning effort controls when models think.">
            <Switch aria-label="Reasoning models" checked={Boolean(entry.reasoning)} onCheckedChange={(value) => onChange({ reasoning: value })} />
          </FormField>
          {entry.models === 'typed' ? <TypedModelsEditor entry={entry} onChange={onChange} /> : null}
        </div>
        <FormField label="Key" hint={entry.apiKey === 'required' ? 'Required by this server.' : 'Sent when it is set.'}>
          <CredentialInput id={credentialId} label="Key" value={secretDrafts[credentialId] ?? ''} stored={Boolean(status?.set)} preview={status?.preview}
            cleared={Boolean(clearedSecrets[credentialId])} onChange={(value) => setSecretDraft(credentialId, value)}
            onClearedChange={(value) => setSecretCleared(credentialId, value)} placeholder={entry.apiKey === 'optional' ? 'Optional' : 'API key'} />
        </FormField>
        <div className="flex flex-wrap items-center gap-3">
          <Button type="button" variant="outline" size="sm" disabled={testing || Boolean(testBlocked)} title={testBlocked ?? `Check that ${entry.label || 'this endpoint'} answers`}
            onClick={() => void runTest()}>
            {testing ? <Loader2 className="size-3.5 animate-spin" /> : <Plug className="size-3.5" />}Test connection
          </Button>
          {testBlocked && !result ? <span className="text-small text-muted-foreground">{testBlocked}</span> : null}
          {result ? <span className={cn('text-small', result.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-destructive')}>{result.message}</span> : null}
        </div>
        <ProviderConcurrencyFields definition={definition} value={{ enabled: entry.enabled, baseUrl: entry.baseUrl, parallel: entry.parallel, maxParallel: entry.maxParallel, auth: 'api-key' }}
          onChange={(patch) => onChange({ ...(patch.parallel === undefined ? {} : { parallel: patch.parallel }), ...(patch.maxParallel === undefined ? {} : { maxParallel: Math.min(bounds.max, Math.max(bounds.min, patch.maxParallel)) }) })}
          policies={policies} />
        <div className="flex justify-end">
          <Button type="button" variant="outline" size="sm" className="text-destructive" onClick={onRemove}><Trash2 className="size-3.5" />Remove this endpoint</Button>
        </div>
      </div>
    </CollapsibleContent>
  </Collapsible>
}

/**
 * Judges: models that answer typed questions about a state instead of writing text (TypeSafe's Jev and any server speaking its
 * System One API). They are not chat providers and never appear in an agent's model picker; the engines that use them ask them
 * through Conductor, batching every question of a scene into one call.
 */
function Judges() {
  const { decisionProviders } = useCatalog()
  const { settings, update } = useSettingsForm()
  const { data: statuses } = useQuery(secretStatusQuery(decisionProviders.map((def) => def.secretId)))
  const [open, setOpen] = useState<Record<string, boolean>>({})
  const policies = usePolicies()
  if (!decisionProviders.length) return null
  const bounds = policies.validation.providerParallel

  return <div className="flex flex-col gap-3">
    <GroupHeading title="Judges" hint="Typed, calibrated answers for checks and gates — scores, yes/no and boxes, not prose." />
    {decisionProviders.map((def) => {
      const entry = settings.judges?.[def.id] ?? { enabled: false, baseUrl: '', model: '', parallel: def.concurrency.parallel, maxParallel: def.concurrency.maxParallel }
      const status = statuses?.[def.secretId]
      const isOpen = open[def.id] ?? entry.enabled
      const setEntry = (patch: Partial<JudgeSettingsEntry>) => update((prev) => ({ ...prev, judges: { ...prev.judges, [def.id]: { ...entry, ...patch } } }))
      return <JudgeCard key={def.id} def={def} entry={entry} status={status} bounds={bounds} isOpen={isOpen}
        onOpenChange={(value) => setOpen((prev) => ({ ...prev, [def.id]: value }))} onChange={setEntry} />
    })}
  </div>
}

function JudgeCard({ def, entry, status, bounds, isOpen, onOpenChange, onChange }: {
  def: DecisionProviderDefinition
  entry: JudgeSettingsEntry
  status: SecretStatus | undefined
  bounds: { min: number; max: number }
  isOpen: boolean
  onOpenChange: (open: boolean) => void
  onChange: (patch: Partial<JudgeSettingsEntry>) => void
}) {
  const { secretDrafts, setSecretDraft, clearedSecrets, setSecretCleared, saved } = useSettingsForm()
  const credentialId = def.secretId
  const what = [def.modalities.includes('image') ? 'words and pictures' : 'words', def.primitives.join(', ')].join(' · ')
  const test = useServerFn(testJudgeConnection)
  const [result, setResult] = useState<ProviderTestResult | null>(null)
  const [testing, setTesting] = useState(false)
  // the test asks the saved connection, so unsaved edits have to go out first
  const savedEntry = saved.judges?.[def.id]
  const connection = (item: JudgeSettingsEntry | undefined) => JSON.stringify([item?.enabled, item?.baseUrl, item?.model])
  const unsaved = connection(entry) !== connection(savedEntry) || Boolean(secretDrafts[credentialId]?.trim()) || Boolean(clearedSecrets[credentialId])
  const testBlocked = !savedEntry?.enabled
    ? entry.enabled ? `Save to test ${def.label}.` : `Turn ${def.label} on and save to test it.`
    : unsaved ? 'Save your changes to test them.' : null
  // a result belongs to the connection it tested
  useEffect(() => { setResult(null) }, [connection(savedEntry)])
  const runTest = async () => {
    setTesting(true)
    try {
      const res = await test({ data: { judge: def.id } })
      setResult(res.ok ? { ok: true, message: `Answered in ${res.ms} ms · ${res.model}` } : { ok: false, message: res.error })
    } catch (cause) {
      setResult({ ok: false, message: cause instanceof Error ? cause.message : 'The test request failed.' })
    } finally {
      setTesting(false)
    }
  }

  return <Collapsible open={isOpen} onOpenChange={onOpenChange} className="flex w-full flex-col overflow-hidden rounded-lg border border-border bg-card">
    <div className="flex items-center gap-3 px-4 py-3">
      <CollapsibleTrigger asChild>
        <button type="button" aria-expanded={isOpen} className="flex min-w-0 flex-1 items-center gap-2.5 text-left">
          <ChevronDown className={cn('size-4 shrink-0 text-muted-foreground transition-transform', isOpen && 'rotate-180')} />
          <span className="min-w-0">
            <span className="block truncate text-ui font-semibold text-card-foreground">{def.label}</span>
            <span className="block truncate font-mono text-small text-muted-foreground">
              {def.description} · {status ? status.set ? `stored · ${status.preview}` : def.apiKey === 'optional' ? 'no key' : 'not set' : 'checking…'}
            </span>
          </span>
        </button>
      </CollapsibleTrigger>
      <Switch aria-label={`Enable ${def.label}`} checked={entry.enabled} onCheckedChange={(value) => onChange({ enabled: value })} />
    </div>
    <CollapsibleContent className="border-t border-border">
      <div className="space-y-6 p-4">
        <p className="text-small text-muted-foreground">Answers {what}.</p>
        <div className="grid gap-4 @md/settings:grid-cols-2">
          <FormField label="Address" hint={def.customBaseUrl ? 'Your server, ending in /v1.' : `Empty: ${def.defaultBaseUrl}`}>
            <Input value={entry.baseUrl} onChange={(event) => onChange({ baseUrl: event.target.value.trim() })}
              placeholder={def.defaultBaseUrl || 'http://10.0.0.5:8080/v1'} className="font-mono" />
          </FormField>
          <FormField label="Model" hint={def.fallbackModelIds[0] ? `Empty: ${def.fallbackModelIds[0]}` : 'The model id this server answers with.'}>
            <Input value={entry.model} onChange={(event) => onChange({ model: event.target.value.trim() })}
              placeholder={def.fallbackModelIds[0] ?? 'model id'} className="font-mono" />
          </FormField>
        </div>
        <FormField label="Key" hint={def.apiKey === 'optional' ? 'Sent when it is set.' : 'Required by this service.'}>
          <CredentialInput id={credentialId} label="Key" value={secretDrafts[credentialId] ?? ''} stored={Boolean(status?.set)} preview={status?.preview}
            cleared={Boolean(clearedSecrets[credentialId])} onChange={(value) => setSecretDraft(credentialId, value)}
            onClearedChange={(value) => setSecretCleared(credentialId, value)} placeholder={def.apiKey === 'optional' ? 'Optional' : 'API key'} />
        </FormField>
        <div className="flex flex-wrap items-center gap-3">
          <Button type="button" variant="outline" size="sm" disabled={testing || Boolean(testBlocked)} title={testBlocked ?? `Ask ${def.label} one question with a known answer`}
            onClick={() => void runTest()}>
            {testing ? <Loader2 className="size-3.5 animate-spin" /> : <Plug className="size-3.5" />}Test connection
          </Button>
          {testBlocked && !result ? <span className="text-small text-muted-foreground">{testBlocked}</span> : null}
          {result ? <span className={cn('text-small', result.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-destructive')}>{result.message}</span> : null}
        </div>
        <div className="grid gap-4 @md/settings:grid-cols-2">
          <FormField label="Several at once" hint="Questions are batched per scene; this is how many calls run side by side.">
            <Switch aria-label="Several at once" checked={entry.parallel} onCheckedChange={(value) => onChange({ parallel: value })} />
          </FormField>
          <FormField label="At most" hint={`${bounds.min}–${bounds.max}`}>
            <NumberBox value={entry.maxParallel} min={bounds.min} max={bounds.max} integer disabled={!entry.parallel}
              ariaLabel="At most" onCommit={(value: number) => onChange({ maxParallel: value })} />
          </FormField>
        </div>
      </div>
    </CollapsibleContent>
  </Collapsible>
}

/** Sound: voices, dialogue, sound effects and music (ElevenLabs first), asked through Conductor like every provider. */
function Sound() {
  const { soundProviders } = useCatalog()
  const { settings, update } = useSettingsForm()
  const { data: statuses } = useQuery(secretStatusQuery((soundProviders ?? []).map((def) => def.secretId)))
  const [open, setOpen] = useState<Record<string, boolean>>({})
  const policies = usePolicies()
  if (!soundProviders?.length) return null
  const bounds = policies.validation.providerParallel

  return <div className="flex flex-col gap-3">
    <GroupHeading title="Sound" hint="Voices, dialogue, sound effects and music for films — spoken lines are made here, never by a chat model." />
    {soundProviders.map((def) => {
      const entry = settings.sound?.[def.id] ?? { enabled: false, baseUrl: '', model: '', parallel: def.concurrency.parallel, maxParallel: def.concurrency.maxParallel }
      const status = statuses?.[def.secretId]
      const isOpen = open[def.id] ?? entry.enabled
      const setEntry = (patch: Partial<SoundSettingsEntry>) => update((prev) => ({ ...prev, sound: { ...prev.sound, [def.id]: { ...entry, ...patch } } }))
      return <SoundCard key={def.id} def={def} entry={entry} status={status} bounds={bounds} isOpen={isOpen}
        onOpenChange={(value) => setOpen((prev) => ({ ...prev, [def.id]: value }))} onChange={setEntry} />
    })}
  </div>
}

const SOUND_WORDS: Record<string, string> = { speech: 'speech', dialogue: 'dialogue', 'voice-design': 'voice design', 'sound-effects': 'sound effects', music: 'music' }

function SoundCard({ def, entry, status, bounds, isOpen, onOpenChange, onChange }: {
  def: SoundProviderDefinition
  entry: SoundSettingsEntry
  status: SecretStatus | undefined
  bounds: { min: number; max: number }
  isOpen: boolean
  onOpenChange: (open: boolean) => void
  onChange: (patch: Partial<SoundSettingsEntry>) => void
}) {
  const { secretDrafts, setSecretDraft, clearedSecrets, setSecretCleared, saved } = useSettingsForm()
  const credentialId = def.secretId
  const what = def.capabilities.map((item) => SOUND_WORDS[item] ?? item).join(', ')
  const test = useServerFn(testSoundConnection)
  const [result, setResult] = useState<ProviderTestResult | null>(null)
  const [testing, setTesting] = useState(false)
  // the test asks the saved connection, so unsaved edits have to go out first
  const savedEntry = saved.sound?.[def.id]
  const connection = (item: SoundSettingsEntry | undefined) => JSON.stringify([item?.enabled, item?.baseUrl, item?.model])
  const unsaved = connection(entry) !== connection(savedEntry) || Boolean(secretDrafts[credentialId]?.trim()) || Boolean(clearedSecrets[credentialId])
  const testBlocked = !savedEntry?.enabled
    ? entry.enabled ? `Save to test ${def.label}.` : `Turn ${def.label} on and save to test it.`
    : unsaved ? 'Save your changes to test them.' : null
  // a result belongs to the connection it tested
  useEffect(() => { setResult(null) }, [connection(savedEntry)])
  const runTest = async () => {
    setTesting(true)
    try {
      const res = await test({ data: { sound: def.id } })
      setResult(res.ok ? { ok: true, message: `${res.models} models · ${res.ms} ms` } : { ok: false, message: res.error })
    } catch (cause) {
      setResult({ ok: false, message: cause instanceof Error ? cause.message : 'The test request failed.' })
    } finally {
      setTesting(false)
    }
  }

  return <Collapsible open={isOpen} onOpenChange={onOpenChange} className="flex w-full flex-col overflow-hidden rounded-lg border border-border bg-card">
    <div className="flex items-center gap-3 px-4 py-3">
      <CollapsibleTrigger asChild>
        <button type="button" aria-expanded={isOpen} className="flex min-w-0 flex-1 items-center gap-2.5 text-left">
          <ChevronDown className={cn('size-4 shrink-0 text-muted-foreground transition-transform', isOpen && 'rotate-180')} />
          <span className="min-w-0">
            <span className="block truncate text-ui font-semibold text-card-foreground">{def.label}</span>
            <span className="block truncate font-mono text-small text-muted-foreground">
              {def.description} · {status ? status.set ? `stored · ${status.preview}` : def.apiKey === 'optional' ? 'no key' : 'not set' : 'checking…'}
            </span>
          </span>
        </button>
      </CollapsibleTrigger>
      <Switch aria-label={`Enable ${def.label}`} checked={entry.enabled} onCheckedChange={(value) => onChange({ enabled: value })} />
    </div>
    <CollapsibleContent className="border-t border-border">
      <div className="space-y-6 p-4">
        <p className="text-small text-muted-foreground">Makes {what}.</p>
        <div className="grid gap-4 @md/settings:grid-cols-2">
          <FormField label="Address" hint={`Empty: ${def.defaultBaseUrl}`}>
            <Input value={entry.baseUrl} onChange={(event) => onChange({ baseUrl: event.target.value.trim() })}
              placeholder={def.defaultBaseUrl} className="font-mono" />
          </FormField>
          <FormField label="Default speech model" hint="Empty: eleven_v4, the expressive model used for every line; the test lists what your account offers">
            <Input value={entry.model} onChange={(event) => onChange({ model: event.target.value.trim() })}
              placeholder={def.fallbackModelIds[0] ?? 'model id'} className="font-mono" />
          </FormField>
        </div>
        <FormField label="Key" hint={def.apiKey === 'optional' ? 'Sent when it is set.' : 'Required by this service.'}>
          <CredentialInput id={credentialId} label="Key" value={secretDrafts[credentialId] ?? ''} stored={Boolean(status?.set)} preview={status?.preview}
            cleared={Boolean(clearedSecrets[credentialId])} onChange={(value) => setSecretDraft(credentialId, value)}
            onClearedChange={(value) => setSecretCleared(credentialId, value)} placeholder={def.apiKey === 'optional' ? 'Optional' : 'API key'} />
        </FormField>
        <div className="flex flex-wrap items-center gap-3">
          <Button type="button" variant="outline" size="sm" disabled={testing || Boolean(testBlocked)} title={testBlocked ?? `List the models ${def.label} offers`}
            onClick={() => void runTest()}>
            {testing ? <Loader2 className="size-3.5 animate-spin" /> : <Plug className="size-3.5" />}Test connection
          </Button>
          {testBlocked && !result ? <span className="text-small text-muted-foreground">{testBlocked}</span> : null}
          {result ? <span className={cn('text-small', result.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-destructive')}>{result.message}</span> : null}
        </div>
        <div className="grid gap-4 @md/settings:grid-cols-2">
          <FormField label="Several at once" hint="How many calls run side by side.">
            <Switch aria-label="Several at once" checked={entry.parallel} onCheckedChange={(value) => onChange({ parallel: value })} />
          </FormField>
          <FormField label="At most" hint={`${bounds.min}–${bounds.max}`}>
            <NumberBox value={entry.maxParallel} min={bounds.min} max={bounds.max} integer disabled={!entry.parallel}
              ariaLabel="At most" onCommit={(value: number) => onChange({ maxParallel: value })} />
          </FormField>
        </div>
      </div>
    </CollapsibleContent>
  </Collapsible>
}

function keyStatusText(
  def: ProviderDefinition,
  status: SecretStatus | undefined,
): string {
  if (!status) return 'checking…'
  if (status.set) return `stored · ${status.preview}`
  return def.apiKey === 'optional' ? 'no key' : 'not set'
}

function LiveModelsPreview({ providerId, onPickDefault }: { providerId: string; onPickDefault: (model: ProviderModel) => void }) {
  const { settings } = useSettingsForm()
  const query = useQuery({
    queryKey: ['provider-models', providerId, 'preview'],
    queryFn: () => listProviderModels({ data: { provider: providerId } }),
    retry: false,
  })
  const models = query.data?.ok ? query.data.models : []
  const poolSize = query.data?.ok ? query.data.poolSize : undefined
  const boxes = poolSize !== undefined ? Math.max(1, poolSize) : 1
  return (
    <div className="space-y-2 rounded-md border border-border/70 bg-muted/20 p-3">
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <p className="text-small font-medium text-foreground">Discovered models{query.data?.ok ? ` (${models.length})` : ''}</p>
            {poolSize !== undefined ? (
              <Badge tone={poolSize > 0 ? 'good' : 'warn'} shape="pill" className="font-mono text-[11px]">
                {poolSize} {poolSize === 1 ? 'backend' : 'backends'}
              </Badge>
            ) : null}
          </div>
          <p className="text-[11px] text-muted-foreground">Live metadata from <span className="font-mono">/v1/models</span> (context sizes, capabilities, per-model concurrency, llama-swap metadata).</p>
        </div>
        <Button type="button" variant="outline" size="sm" disabled={query.isFetching} onClick={() => void query.refetch()}>
          <RefreshCw className={cn('size-3', query.isFetching && 'animate-spin')} />Refresh
        </Button>
      </div>
      {query.isFetching && !query.data ? (
        <p className="text-small text-muted-foreground">Loading models…</p>
      ) : query.data && !query.data.ok ? (
        <p className="text-small text-destructive">{query.data.error}</p>
      ) : models.length === 0 ? (
        <p className="text-small text-muted-foreground">No models reported by this gateway.</p>
      ) : (
        <ul className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
          {models.map((item) => {
            const isActiveDefault = settings.defaultModel?.provider === providerId && settings.defaultModel?.model === item.id
            const effectiveParallel = item.maxParallel !== undefined ? item.maxParallel * boxes : poolSize !== undefined ? boxes : undefined
            return (
              <li key={item.id} className="flex flex-wrap items-center justify-between gap-2 rounded border border-border/60 bg-background px-2.5 py-2">
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="truncate font-mono text-small font-medium text-foreground">{item.id}</span>
                    {item.contextWindow ? <Badge tone="muted" className="font-mono">{formatContextLength(item.contextWindow)} ctx</Badge> : null}
                    {item.maxOutput ? <Badge tone="muted" className="font-mono">{formatContextLength(item.maxOutput)} out</Badge> : null}
                    {effectiveParallel !== undefined ? (
                      <Badge tone="muted" className="font-mono">{effectiveParallel === 1 ? '1 at a time' : `${effectiveParallel} concurrent`}</Badge>
                    ) : null}
                    {item.vision ? <Badge tone="good">Vision</Badge> : null}
                    {item.tools === true ? <Badge tone="accent">Tools</Badge> : null}
                    {item.tools === false ? <Badge tone="warn">No tools</Badge> : null}
                    {item.reasoning ? <Badge tone="accent">Reasoning</Badge> : null}
                    {item.group ? <Badge tone="muted">group: {item.group}</Badge> : null}
                    {item.aliases?.map((alias) => <Badge key={alias} tone="muted" className="font-mono">{alias}</Badge>)}
                  </div>
                </div>
                {isActiveDefault
                  ? <Badge tone="accent" shape="pill" className="shrink-0">Default</Badge>
                  : <Button type="button" variant="outline" size="sm" className="shrink-0" onClick={() => onPickDefault(item)}>Use as default</Button>}
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

function ProviderCard({
  def,
  entry,
  status,
  isOpen,
  onOpenChange,
  onPickDefaultProvider,
}: {
  def: ProviderDefinition
  entry: ProviderSettingsEntry
  status: SecretStatus | undefined
  isOpen: boolean
  onOpenChange: (open: boolean) => void
  onPickDefaultProvider: (provider: string) => void
}) {
  const queryClient = useQueryClient()
  const { settings, update, save, saved, secretDrafts, setSecretDraft, clearedSecrets, setSecretCleared } = useSettingsForm()
  const policies = usePolicies()
  const credentialId = def.secretId
  const credentialStatus = useQuery(secretStatusQuery([credentialId])).data?.[credentialId]
  const test = useServerFn(testProviderConnection)
  const signIn = useSignInStatus(def)
  const signedInMode = Boolean(def.signIn) && entry.auth === 'sign-in'
  const isDefault = settings.defaultModel?.provider === def.id
  const [result, setResult] = useState<ProviderTestResult | null>(null)
  const [testing, setTesting] = useState(false)
  // The test runs on the saved connection: it waits for the provider to be on and its connection changes saved.
  const savedEntry = saved.providers[def.id]
  const connection = (item: ProviderSettingsEntry | undefined) => JSON.stringify([item?.enabled, item?.baseUrl, item?.auth])
  const unsaved = connection(entry) !== connection(savedEntry) || Boolean(secretDrafts[credentialId]?.trim()) || Boolean(clearedSecrets[credentialId])
  const testBlocked = !savedEntry?.enabled
    ? entry.enabled ? `Save to test ${def.label}.` : `Turn ${def.label} on and save to test it.`
    : unsaved ? 'Save your changes to test them.' : null
  // a result belongs to the connection it tested
  const savedConnection = `${connection(savedEntry)}${credentialStatus?.preview ?? ''}${credentialStatus?.set ?? ''}`
  useEffect(() => { setResult(null) }, [savedConnection])

  function setEntry(patch: Partial<ProviderSettingsEntry>) {
    update((prev) => ({
      ...prev,
      providers: {
        ...prev.providers,
        [def.id]: { ...entry, ...patch },
      },
    }))
  }

  async function runTest() {
    setTesting(true)
    try {
      const res = await test({ data: { provider: def.id } })
      const poolSuffix = res.ok && res.poolSize !== undefined ? ` · ${res.poolSize} ${res.poolSize === 1 ? 'backend' : 'backends'}` : ''
      setResult(res.ok ? { ok: true, message: `Connected · ${res.models} ${res.models === 1 ? 'model' : 'models'} available${poolSuffix}` } : { ok: false, message: res.error })
    } catch (cause) {
      setResult({ ok: false, message: cause instanceof Error ? cause.message : 'The test request failed.' })
    } finally {
      setTesting(false)
    }
  }

  const pickAsDefault = async () => {
    onPickDefaultProvider(def.id)
    const cachedPreview = queryClient.getQueryData<ListModelsResult>(['provider-models', def.id, 'preview'])
    const firstListed = cachedPreview?.ok ? cachedPreview.models[0]?.id : undefined
    const model = firstListed ?? def.fallbackModelIds[0]
    if (model) {
      await save({ ...settings, defaultModel: { provider: def.id, model } })
    } else {
      update((prev) => ({ ...prev, defaultModel: null }))
    }
    document.getElementById('default-ai-section')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }

  return (
    <Collapsible
      open={isOpen}
      onOpenChange={onOpenChange}
      className="flex w-full flex-col overflow-hidden rounded-lg border border-border bg-card"
    >
      <div className="flex items-center gap-3 px-4 py-3">
        <CollapsibleTrigger asChild>
          <button
            type="button"
            aria-expanded={isOpen}
            className="flex min-w-0 flex-1 items-center gap-2.5 text-left"
          >
            <ChevronDown
              className={cn(
                'size-4 shrink-0 text-muted-foreground transition-transform',
                isOpen && 'rotate-180',
              )}
            />
            <span className="min-w-0">
              <span className="flex items-center gap-2">
                <span className="truncate text-ui font-semibold text-card-foreground">
                  {def.label}
                </span>
                {isDefault ? <Badge tone="accent" shape="pill" className="shrink-0">Default</Badge> : null}
              </span>
              <span className="block truncate font-mono text-small text-muted-foreground">
                {def.description} · {signedInMode ? signInStatusText(signIn.data) : keyStatusText(def, status)}
              </span>
            </span>
          </button>
        </CollapsibleTrigger>
        {entry.enabled && !isDefault ? (
          <Button type="button" variant="outline" size="sm" className="shrink-0" onClick={() => void pickAsDefault()}>
            <Star className="size-3" />Set as default
          </Button>
        ) : null}
        <Switch
          aria-label={`Enable ${def.label}`}
          checked={entry.enabled}
          onCheckedChange={(value) => setEntry({ enabled: value })}
        />
      </div>
      <CollapsibleContent className="border-t border-border">
        <div className="space-y-6 p-4"><ProviderConnectionFields definition={def} value={entry} onChange={setEntry} signInApi={providerSignInApi} testing={testing} result={result} testBlocked={testBlocked} onTest={() => void runTest()}
          credential={{ value: secretDrafts[credentialId] ?? '', stored: Boolean(credentialStatus?.set), preview: credentialStatus?.preview, cleared: Boolean(clearedSecrets[credentialId]), onChange: (value) => setSecretDraft(credentialId, value), onClearedChange: (value) => setSecretCleared(credentialId, value), placeholder: def.apiKey === 'optional' ? 'Optional' : 'API key' }}
        />{def.id === 'llm-gate' && savedEntry?.enabled && !unsaved && Boolean(credentialStatus?.set) ? <LiveModelsPreview providerId={def.id} onPickDefault={(model) => void save({ ...settings, defaultModel: { provider: def.id, model: model.id } })} /> : null}<ProviderConcurrencyFields definition={def} value={entry} onChange={setEntry} policies={policies} /></div>
      </CollapsibleContent>
    </Collapsible>
  )
}

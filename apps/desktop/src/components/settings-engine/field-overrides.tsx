import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Trash2 } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { ModelPicker, ProviderSelect } from '~/components/model-picker'
import { Button } from '~/components/ui/button'
import { SecretInput } from '~/components/ui/secret-input'
import { useCatalog } from '~/lib/catalog/context'
import type { AppCatalog } from '~/lib/catalog/schema'
import { engineRegistry } from '~/lib/engines'
import type { AppPolicies } from '~/lib/policies/schema'
import { getProvider } from '~/lib/providers'
import { clearSecret, secretStatusQuery, setSecret } from '~/lib/secrets'
import type { JsonValue } from './editor-model'

/**
 * Settings that mean more than their stored type (a provider id, a model id, the way a provider authenticates) get the
 * controls the rest of the app uses for them, in the structured editor. Plain values get their schema's control.
 */

export type FieldContext = { path: readonly string[]; value: JsonValue; parent: JsonValue; root: JsonValue; disabled: boolean; onChange: (value: JsonValue) => void }
export type FieldOverride = {
  control?: (context: FieldContext) => ReactNode
  choiceLabel?: (value: string | number | boolean) => string
  /** What "Set" puts in place of none, when the schema's starting value is not a useful one. */
  empty?: () => JsonValue
}
/** What a row is called in place of its stored name, and what it does (its tooltip). */
export type FieldLabel = { label: string; help?: string }
export type FieldOverrides = {
  field(path: readonly string[]): FieldOverride | null
  /** A readable name for a stored name (the stored one stays in the tooltip); null shows the stored name. */
  label?(path: readonly string[]): FieldLabel | null
  /** Rows a node shows after its own entries that are not stored in the document (a provider's API key). */
  extraRows?(path: readonly string[], value: JsonValue): ReactNode
  /** The names of those rows, so they align with the node's other values. */
  extraNames?(path: readonly string[], value: JsonValue): string[]
}

const record = (value: JsonValue): Record<string, JsonValue> => value !== null && typeof value === 'object' && !Array.isArray(value) ? value : {}
const AUTH_LABELS: Record<string, string> = { 'api-key': 'API key', 'sign-in': 'Account sign-in' }
export const CONTROL = 'h-7 px-2 text-small'

/** The provider an agent's settings name, and whether a provider is turned on, from the same document. */
function ProviderField({ value, root, disabled, onChange }: FieldContext) {
  const rootObj = record(root)
  const providers = record(rootObj.providers)
  const custom = Array.isArray(rootObj.customProviders) ? rootObj.customProviders : []
  return <ProviderSelect value={String(value)} onChange={onChange} disabled={disabled} className={`${CONTROL} pr-7`} containerClassName="w-64"
    enabled={(id) => {
      if (Object.hasOwn(providers, id)) return record(providers[id]).enabled === true
      return custom.some((entry) => record(entry).id === id && record(entry).enabled === true)
    }} />
}

function ModelField({ value, parent, disabled, onChange }: FieldContext) {
  return <ModelPicker compact provider={String(record(parent).provider ?? '')} model={String(value)} disabled={disabled} onChange={onChange} />
}

/** A provider's API key: kept in the global private secrets file, never in this document. */
function ProviderKeyRow({ providerId, label }: { providerId: string; label: (content: ReactNode) => ReactNode }) {
  const catalog = useCatalog()
  const queryClient = useQueryClient()
  const definition = getProvider(providerId, catalog)
  const secretId = definition?.secretId ?? ''
  const status = useQuery({ ...secretStatusQuery([secretId]), enabled: Boolean(secretId) })
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const stored = status.data?.[secretId]
  async function apply(value: string | null) {
    setBusy(true)
    try {
      if (value === null) await clearSecret({ data: { id: secretId } }); else await setSecret({ data: { id: secretId, value } })
      setDraft('')
      await queryClient.invalidateQueries({ queryKey: ['secret-status'] })
    } finally { setBusy(false) }
  }
  if (!definition) return null
  return label(<form className="flex min-w-0 flex-1 items-center gap-1.5" onSubmit={(event) => { event.preventDefault(); if (draft.trim()) void apply(draft.trim()) }}>
    <SecretInput aria-label={`${definition.label} API key`} value={draft} disabled={busy} onChange={(event) => setDraft(event.target.value)}
      placeholder={stored?.set ? `Saved (${stored.preview}) · type to replace` : 'Not set'} className={`${CONTROL} max-w-sm flex-1 font-mono`} />
    {draft.trim() ? <Button type="submit" size="xs" disabled={busy}><Check className="size-3" />Save key</Button> : null}
    {stored?.set && !draft ? <Button type="button" size="xs" variant="ghost" disabled={busy} onClick={() => void apply(null)} title="Remove the saved key"><Trash2 className="size-3" />Remove</Button> : null}
  </form>)
}

/**
 * Labels by path. A pattern is a dotted path (`*` matches any one name) matched against the whole path, or a single
 * name matched wherever it appears; the whole-path patterns win.
 */
function labels(entries: Record<string, FieldLabel | string>, names: (path: readonly string[]) => string | null = () => null) {
  const patterns = Object.entries(entries).map(([pattern, entry]) => ({ parts: pattern.split('.'), entry: typeof entry === 'string' ? { label: entry } : entry }))
  return (path: readonly string[]): FieldLabel | null => {
    const exact = patterns.find(({ parts }) => parts.length > 1 && parts.length === path.length && parts.every((part, index) => part === '*' || part === path[index]))
    if (exact) return exact.entry
    const named = names(path)
    if (named) return { label: named }
    return patterns.find(({ parts }) => parts.length === 1 && parts[0] === path.at(-1))?.entry ?? null
  }
}


/** An image agent's models: the same fields /config sets in a workspace. */
const IMAGE_INFERENCE_LABELS: Record<string, FieldLabel | string> = {
  imageInference: { label: 'Image models', help: 'The engine, model and LoRA stack new workspaces start with. A workspace sets its own with /config in the agent panel.' },
  engine: { label: 'Engine', help: 'The image engine that generates.' },
  model: { label: 'Model', help: 'A model file in the engine\'s ComfyUI folder; empty: choose one with /config.' },
  loras: { label: 'LoRA stack', help: 'LoRAs applied in order (a file in the LoRA folder, and its strength); empty: no LoRA.' },
  name: { label: 'File', help: 'The LoRA file, a path inside the LoRA folder.' },
  strength: 'Strength',
  vae: { label: 'VAE', help: 'For engines that take one (SDXL): empty is the standard VAE, none the checkpoint\'s own, a name that VAE.' },
  textEncoder: { label: 'Text encoder', help: 'For engines that take one (FLUX 3 Klein): empty is the engine\'s own, a name that installed file.' },
  clipSkip: { label: 'Clip skip', help: 'For engines that take one (SDXL); empty: the preset\'s.' },
  refine: { label: 'Second pass', help: 'For engines that have one (SDXL): the picture is drawn, enlarged and redrawn lightly. Empty: the engine\'s default; off: none.' },
  face: { label: 'Face pass', help: 'For engines that have one (SDXL): every face found in the picture is redrawn at a size the model draws well. Empty: the engine\'s default; off: none.' },
  mode: { label: 'Mode', help: '“on”: the settings below; “off”: no second pass or face pass.' },
  scale: { label: 'Scale', help: 'How many times larger the second pass makes the picture.' },
  upscaler: { label: 'Upscaler', help: '“auto” picks the photo model for a realistic checkpoint and the art model otherwise; “latent” enlarges inside the model; “photo” and “art” are 4x upscale models.' },
  size: { label: 'Redraw size', help: 'The side a face is redrawn at (the face pass).' },
  padding: { label: 'Padding', help: 'How many face widths around a face the redraw sees (the face pass).' },
  threshold: { label: 'Detection threshold', help: 'The least confidence the face detector needs to take something for a face.' },
  feather: { label: 'Feather', help: 'The width in pixels a redrawn face is blended into the picture over.' },
  edit: { label: 'Edits', help: 'What edits run on: the generation engine and model, or an engine of their own.' },
  use: { label: 'Use', help: '“generation”: the same engine and model; “engine”: the engine and model below.' },
}

function workspaceSettings(catalog: AppCatalog, policies: AppPolicies): FieldOverrides {
  const engine = (value: string | number | boolean) => engineRegistry(catalog).image.find((item) => item.id === value)?.label ?? String(value)
  return {
    field(path) {
      if (!path.includes('imageInference')) return null
      if (path.at(-1) === 'engine') return { choiceLabel: engine }
      return null
    },
    label: labels({
      nsfw: { label: 'Allow NSFW', help: 'Shows NSFW controls (weightroom\'s “Show NSFW” included) and NSFW search results. Off: they\'re hidden.' },
      tree: { label: 'Trees', help: 'Spacing of the side panels\' trees.' },
      'tree.indent': { label: 'Indent', help: 'Per level, in px (the control size lines children up under their parent\'s icon).' },
      'tree.gap': { label: 'Gap', help: 'Between the expand control and the label, in px.' },
      'tree.control': { label: 'Control size', help: 'The expand control, in px.' },
      typography: { label: 'Typography', help: 'Fonts and sizes (px) of this workspace\'s text.' },
      sans: 'Sans font', serif: 'Serif font', mono: 'Monospace font',
      baseSize: 'Body size', headingSize: 'Heading size', uiSize: 'Interface size', monoSize: 'Monospace size', smallSize: 'Small text size',
      tabs: { label: 'Tabs', help: 'Overrides of Settings › Tabs; left out: the app default.' },
      'tabs.preview': { label: 'Preview tab', help: 'Off: every tab stays until you close it. On: opening something replaces the preview tab until you double-click it to keep it.' },
      'tabs.limit': { label: 'Tab limit', help: 'At most this many tabs; the least recently used close first.' },
      agents: { label: 'Image agents', help: 'Each image-making agent\'s models.' },
      ...IMAGE_INFERENCE_LABELS,
    }, (path) => path.length === 2 && path[0] === 'agents' ? catalog.agentProfiles.find((profile) => profile.id === path[1])?.name ?? null : null),
  }
}

function creationDefaults(): FieldOverrides {
  const size = {
    width: { label: 'Width', help: 'In px. Left out: an automatic size from the model\'s own sizes (Weightroom).' },
    height: { label: 'Height', help: 'In px. Left out: an automatic size from the model\'s own sizes (Weightroom).' },
    aspect: { label: 'Aspect', help: 'Framing for the automatic size when width/height are left out, e.g. "2:3" (portrait first); not a size itself.' },
    steps: { label: 'Steps', help: 'Sampling steps.' }, seed: { label: 'Seed', help: 'Empty: a new random seed for every image.' },
  }
  return {
    field: () => null,
    label: labels({
      imageSession: { label: 'Image sessions', help: 'Defaults of a new Make session.' },
      'imageSession.settings': { label: 'Image', help: 'Size, steps and seed of session images.' },
      ...size,
    }),
  }
}

/** The fields of `app/settings` (agents' provider and model, providers' authentication and key). */
function appSettings(label: (name: string, content: ReactNode) => ReactNode, catalog: AppCatalog): FieldOverrides {
  const agentField = (path: readonly string[], name: string) =>
    (path.length === 3 && (path[0] === 'agents' || path[0] === 'proxyAgents') && path[2] === name)
    || (path.length === 2 && path[0] === 'judge' && path[1] === name)
  return {
    field(path) {
      if (agentField(path, 'provider')) return { control: (context) => <ProviderField {...context} /> }
      if (agentField(path, 'model')) return { control: (context) => <ModelField {...context} /> }
      if (path.length === 3 && path[0] === 'providers' && path[2] === 'auth') return { choiceLabel: (value) => AUTH_LABELS[String(value)] ?? String(value) }
      return null
    },
    label: labels({
      agents: { label: 'Workspace agents', help: 'The model each agent in the workspace panels runs on, and its optional toolsets.' },
      proxyAgents: { label: 'Helper agents', help: 'Agents other agents call (research).' },
      judge: { label: 'Picture judge', help: 'The model that describes imported pictures.' },
      provider: 'Provider', model: 'Model',
      toolsets: { label: 'Optional toolsets', help: 'Toolsets this agent may use besides its required ones.' },
      providers: { label: 'Providers', help: 'Model providers: turned on, where they are, how many requests run at once and how they authenticate.' },
      customProviders: { label: 'Your own endpoints', help: 'Custom OpenAI- or Anthropic-compatible servers added in Settings › AI Providers.' },
      enabled: 'Enabled', baseUrl: { label: 'Base URL', help: 'Empty: the provider\'s default address.' },
      parallel: { label: 'Parallel', help: 'Run several requests at once.' }, maxParallel: { label: 'Max parallel', help: 'Requests that run at once when parallel.' },
      auth: 'Authentication', apiKey: { label: 'API key', help: 'Stored in the private secrets file on this machine, never in this document.' },
      tabs: 'Tabs', 'tabs.preview': 'Preview tab', 'tabs.limit': 'Tab limit',
    }, (path) => {
      if (path.length === 2 && path[0] === 'agents') return catalog.agentProfiles.find((profile) => profile.id === path[1])?.name ?? null
      if (path.length === 2 && path[0] === 'proxyAgents') return catalog.proxyAgents.find((agent) => agent.id === path[1])?.name ?? null
      if (path.length === 2 && path[0] === 'providers') return catalog.providers.find((provider) => provider.id === path[1])?.label ?? null
      if (path.length === 4 && path[2] === 'toolsets') return [...catalog.toolsets, ...catalog.proxyToolsets].find((toolset) => toolset.id === path[3])?.label ?? null
      return null
    }),
    extraNames: (path, value) => path.length === 2 && path[0] === 'providers' && record(value).auth !== 'sign-in' ? ['apiKey'] : [],
    extraRows(path, value) {
      if (path.length !== 2 || path[0] !== 'providers' || record(value).auth === 'sign-in') return null
      return <ProviderKeyRow providerId={path[1]!} label={(content) => label('apiKey', content)} />
    },
  }
}

/** The overrides of one settings document; `label` draws a row (name column + control). Developer documents have none. */
export function fieldOverridesFor(documentId: string, label: (name: string, content: ReactNode) => ReactNode, catalog: AppCatalog, policies: AppPolicies): FieldOverrides | null {
  switch (documentId) {
    case 'app/settings': return appSettings(label, catalog)
    case 'workspace/settings': return workspaceSettings(catalog, policies)
    case 'workspace/creation': return creationDefaults()
    default: return null
  }
}

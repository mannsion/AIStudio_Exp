import { useState } from 'react'
import type { AiKind, AiProvider, AssistantBounds } from '../../../client/mod.ts'
import {
  useAddAiProvider, useAi, useAiModels, useEndAiSignIn, useRemoveAiProvider, useStartAiSignIn, useTestAiProvider, useUpdateAiProvider, useUpdateAssistant,
} from '../../../react/mod.ts'
import { Badge } from '../primitives/badge.tsx'
import { Button } from '../primitives/button.tsx'
import { ErrorState } from '../primitives/error-state.tsx'
import { Input } from '../primitives/input.tsx'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '../primitives/select.tsx'
import { Spinner } from '../primitives/spinner.tsx'
import { Switch } from '../primitives/switch.tsx'

export type AiProvidersPanelProps = { className?: string }

/** The bounds the assistant keeps, with the field labels and what leaving one empty means. */
const BOUNDS: { key: Exclude<keyof AssistantBounds, 'backoffSeconds'>; label: string; hint: string }[] = [
  { key: 'contextTokens', label: 'Context tokens', hint: 'empty: what the provider reports, else 32768' },
  { key: 'answerTokens', label: 'Answer tokens', hint: 'empty: what the provider reports, else 8192' },
  { key: 'inputChars', label: 'Input characters', hint: 'most page text one run reads (120000)' },
  { key: 'timeoutSeconds', label: 'Timeout (seconds)', hint: 'one model call (600)' },
  { key: 'attempts', label: 'Attempts', hint: 'per model, for a transient failure (3)' },
  { key: 'concurrency', label: 'Concurrency', hint: 'models learned at once (1)' },
]

/**
 * Settings › AI providers: the providers Weightroom's model assistant (and nothing else here) can call, and the
 * assistant's own switch, provider, model and bounds. Keys and sign-in tokens live on the server; this only ever
 * shows whether one is set.
 */
export function AiProvidersPanel({ className }: AiProvidersPanelProps) {
  const ai = useAi()
  if (ai.isPending) return <Spinner className={className} />
  if (ai.isError) return <ErrorState message={ai.error.message} onRetry={() => ai.refetch()} className={className} />
  return (
    <div className={className}>
      <AssistantSection />
      <h2 className="mt-4 text-base font-semibold">AI providers</h2>
      <p className="mb-2 text-small text-muted-foreground">Called directly from this service. Keys are stored in the library home and never shown again.</p>
      <div className="flex flex-col gap-3">
        {ai.data.providers.filter((provider) => provider.builtin).map((provider) => <ProviderCard key={provider.id} provider={provider} />)}
        {ai.data.providers.filter((provider) => !provider.builtin).map((provider) => <ProviderCard key={provider.id} provider={provider} />)}
        <AddCustom />
      </div>
    </div>
  )
}

function AssistantSection() {
  const { data } = useAi()
  const update = useUpdateAssistant()
  const settings = data!.assistant
  const providers = data!.providers.filter((item) => item.configured)
  const provider = data!.providers.find((item) => item.id === settings.providerId) ?? null
  const models = useAiModels(provider?.id ?? null, provider !== null)
  const [model, setModel] = useState(settings.model)
  const [bounds, setBounds] = useState<Record<string, string>>(() => Object.fromEntries(BOUNDS.map(({ key }) => [key, settings.bounds[key] === undefined ? '' : String(settings.bounds[key])])))
  const [backoff, setBackoff] = useState((settings.bounds.backoffSeconds ?? []).join(', '))

  const saveBounds = () => {
    const next: AssistantBounds = {}
    for (const { key } of BOUNDS) if (bounds[key].trim()) next[key] = Number(bounds[key])
    const waits = backoff.split(',').map((part) => part.trim()).filter(Boolean).map(Number)
    if (waits.length) next.backoffSeconds = waits
    update.mutate({ bounds: next })
  }

  return (
    <div className="flex flex-col gap-2">
      <h2 className="text-base font-semibold">Model assistant</h2>
      <label className="flex items-center gap-2 text-ui">
        <Switch checked={settings.enabled} disabled={update.isPending} onCheckedChange={(enabled) => update.mutate({ enabled })} />
        Read model pages and keep a profile on each model
      </label>
      <p className="text-small text-muted-foreground">
        {settings.enabled ? (settings.ready ? 'On. New and changed models are read in the background.' : settings.problem ?? 'On, but not usable yet.') : 'Off. Nothing is sent to any provider.'}
      </p>
      {update.isError && <p className="text-small text-destructive">Not saved: {update.error.message}</p>}
      <div className="flex flex-wrap items-center gap-2">
        <Select value={settings.providerId ?? ''} onValueChange={(providerId) => update.mutate({ providerId })}>
          <SelectTrigger aria-label="Provider"><SelectValue placeholder="Provider" /></SelectTrigger>
          <SelectContent>
            {providers.map((item) => <SelectItem key={item.id} value={item.id}>{item.label}</SelectItem>)}
            {providers.length === 0 && <div className="px-2 py-1.5 text-small text-muted-foreground">Add a key or sign in below first.</div>}
          </SelectContent>
        </Select>
        {(models.data?.models.length ?? 0) > 0 && (
          <Select value={models.data!.models.includes(model) ? model : ''} onValueChange={(id) => { setModel(id); update.mutate({ model: id }) }}>
            <SelectTrigger aria-label="Model from the provider's list"><SelectValue placeholder="Pick a model" /></SelectTrigger>
            <SelectContent>{models.data!.models.map((id) => <SelectItem key={id} value={id}>{id}</SelectItem>)}</SelectContent>
          </Select>
        )}
        <Input
          className="w-64" aria-label="Model" placeholder={models.isPending && provider ? 'Loading models…' : 'Or type a model id'}
          value={model} onChange={(event) => setModel(event.target.value)} onBlur={() => model.trim() !== settings.model && update.mutate({ model })}
        />
      </div>
      {models.data?.catalog === 'codex' && <p className="text-small text-muted-foreground">ChatGPT account models (Codex catalog); a typed id also works.</p>}
      {provider && models.isError && <p className="text-small text-muted-foreground">The provider did not list models ({models.error.message}); type the model id.</p>}
      {update.isError && <p className="text-small text-destructive">{update.error.message}</p>}
      <details className="text-ui">
        <summary className="cursor-pointer text-muted-foreground">Bounds</summary>
        <div className="mt-2 grid max-w-md grid-cols-[1fr_8rem] items-center gap-x-3 gap-y-1.5">
          {BOUNDS.map(({ key, label, hint }) => (
            <label key={key} className="contents">
              <span title={hint}>{label}</span>
              <Input inputMode="numeric" placeholder="default" value={bounds[key]} onChange={(event) => setBounds({ ...bounds, [key]: event.target.value })} />
            </label>
          ))}
          <label className="contents">
            <span title="waits between attempts, the last repeats (5, 30, 120)">Backoff (seconds)</span>
            <Input placeholder="5, 30, 120" value={backoff} onChange={(event) => setBackoff(event.target.value)} />
          </label>
        </div>
        <Button className="mt-2" size="sm" variant="outline" disabled={update.isPending} onClick={saveBounds}>Save bounds</Button>
      </details>
    </div>
  )
}

function ProviderCard({ provider }: { provider: AiProvider }) {
  const update = useUpdateAiProvider()
  const remove = useRemoveAiProvider()
  const test = useTestAiProvider()
  const [key, setKey] = useState('')
  const patch = (body: Parameters<typeof update.mutate>[0]['patch']) => update.mutate({ id: provider.id, patch: body })

  return (
    <div className="flex flex-col gap-2 rounded-md border border-border p-3">
      <div className="flex items-center gap-2">
        <Switch checked={provider.enabled} onCheckedChange={(enabled) => patch({ enabled })} aria-label={`${provider.label} enabled`} />
        <span className="font-medium">{provider.label}</span>
        <Badge variant={provider.configured ? 'secondary' : 'muted'}>{provider.configured ? 'Configured' : 'Not configured'}</Badge>
        <span className="ml-auto flex gap-2">
          <Button size="sm" variant="outline" disabled={test.isPending} onClick={() => test.mutate(provider.id)}>Test connection</Button>
          {!provider.builtin && <Button size="sm" variant="ghost" disabled={remove.isPending} onClick={() => remove.mutate(provider.id)}>Remove</Button>}
        </span>
      </div>
      {test.data && <p className={test.data.ok ? 'text-small text-muted-foreground' : 'text-small text-destructive'}>{test.data.ok ? `Connected${test.data.models === undefined ? '' : `, ${test.data.models} models`}.` : test.data.error}</p>}
      {provider.kind === 'custom' && (
        <Input
          defaultValue={provider.baseUrl} aria-label="Base URL" placeholder="http://llama-server:8080/v1"
          onBlur={(event) => event.target.value.trim() !== provider.baseUrl && patch({ baseUrl: event.target.value })}
        />
      )}
      {provider.account ? <SignIn provider={provider} /> : provider.builtin && <p className="text-small text-muted-foreground">API key only: {provider.label} offers no account sign-in for API use.</p>}
      <div className="flex flex-wrap items-center gap-2">
        <Badge variant={provider.keySet ? 'secondary' : 'outline'}>{provider.keySet ? 'Key set' : 'Key not set'}</Badge>
        <Input type="password" autoComplete="off" className="max-w-xs" aria-label="API key" placeholder={provider.keySet ? 'Replace the key' : provider.kind === 'custom' ? 'API key (optional)' : 'API key'} value={key} onChange={(event) => setKey(event.target.value)} />
        <Button size="sm" variant="outline" disabled={!key.trim() || update.isPending} onClick={() => { patch({ apiKey: key }); setKey('') }}>Save key</Button>
        {provider.keySet && <Button size="sm" variant="ghost" onClick={() => patch({ apiKey: null })}>Clear</Button>}
      </div>
      {provider.account?.signedIn && provider.keySet && (
        <div className="flex flex-wrap items-center gap-2 text-small text-muted-foreground">
          Using the {provider.using === 'account' ? 'account sign-in' : 'API key'}.
          <Button size="xs" variant={provider.auth === 'account' ? 'default' : 'outline'} onClick={() => patch({ auth: 'account' })}>Account first</Button>
          <Button size="xs" variant={provider.auth === 'key' ? 'default' : 'outline'} onClick={() => patch({ auth: 'key' })}>Key first</Button>
        </div>
      )}
      {update.isError && <p className="text-small text-destructive">{update.error.message}</p>}
    </div>
  )
}

const SIGN_IN_LABEL: Partial<Record<AiKind, string>> = { openai: 'Sign in with ChatGPT', xai: 'Sign in with X / SuperGrok' }

function SignIn({ provider }: { provider: AiProvider }) {
  const start = useStartAiSignIn()
  const end = useEndAiSignIn()
  const account = provider.account!
  const login = account.login
  const waiting = login?.phase === 'starting' || login?.phase === 'waiting'
  return (
    <div className="flex flex-col gap-1.5 text-ui">
      <div className="flex items-center gap-2">
        <Badge variant={account.signedIn ? 'secondary' : 'outline'}>{account.signedIn ? `Signed in${account.email ? ` as ${account.email}` : ''}` : 'Not signed in'}</Badge>
        {waiting
          ? <Button size="sm" variant="outline" onClick={() => end.mutate(provider.id)}>Cancel</Button>
          : account.signedIn
          ? <Button size="sm" variant="outline" onClick={() => end.mutate(provider.id)}>Sign out</Button>
          : <Button size="sm" disabled={start.isPending} onClick={() => start.mutate(provider.id)}>{SIGN_IN_LABEL[provider.kind] ?? 'Sign in'}</Button>}
      </div>
      {login?.phase === 'starting' && <p className="text-small text-muted-foreground">Asking {provider.label} for a code…</p>}
      {login?.phase === 'waiting' && login.userCode && login.verificationUri && (
        <p className="text-small">
          Open <a className="underline" href={login.verificationUri} target="_blank" rel="noreferrer">{login.verificationUri}</a> on any device and enter{' '}
          <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-ui">{login.userCode}</code>.
        </p>
      )}
      {login?.phase === 'failed' && <p className="text-small text-destructive">{login.error}</p>}
      {(start.isError || end.isError) && <p className="text-small text-destructive">{(start.error ?? end.error)!.message}</p>}
    </div>
  )
}

function AddCustom() {
  const add = useAddAiProvider()
  const [open, setOpen] = useState(false)
  const [baseUrl, setBaseUrl] = useState('')
  const [apiKey, setApiKey] = useState('')
  if (!open) return <Button className="self-start" size="sm" variant="outline" onClick={() => setOpen(true)}>Add custom OpenAI-compatible server</Button>
  return (
    <div className="flex flex-wrap items-center gap-2 rounded-md border border-dashed border-border p-3">
      <Input className="w-64" aria-label="Base URL" placeholder="http://llama-server:8080/v1" value={baseUrl} onChange={(event) => setBaseUrl(event.target.value)} />
      <Input type="password" autoComplete="off" className="w-56" aria-label="API key" placeholder="API key (optional)" value={apiKey} onChange={(event) => setApiKey(event.target.value)} />
      <Button
        size="sm" disabled={add.isPending || !baseUrl.trim()}
        onClick={() => add.mutate({ kind: 'custom', baseUrl: baseUrl.trim(), apiKey: apiKey.trim() || undefined }, { onSuccess: () => { setApiKey(''); setBaseUrl(''); setOpen(false) } })}
      >
        Add server
      </Button>
      <Button size="sm" variant="ghost" onClick={() => setOpen(false)}>Cancel</Button>
      {add.isError && <p className="basis-full text-small text-destructive">{add.error.message}</p>}
    </div>
  )
}

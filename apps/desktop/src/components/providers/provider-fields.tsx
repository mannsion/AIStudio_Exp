import { CircleCheck, CircleX, LoaderCircle, PlugZap } from 'lucide-react'
import { CredentialInput, type CredentialInputProps } from '~/components/credentials/credential-input'
import { FormField } from '~/components/forms/field'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import type { ProviderSettingsEntry } from '~/lib/app-settings'
import type { AppPolicies } from '~/lib/policies/schema'
import { providerConcurrency, type ProviderDefinition } from '~/lib/providers'
import type { ProviderSignInApi } from '~/hooks/use-provider-sign-in'
import { AuthModeRow, SignInRows } from './provider-sign-in'
import { cn } from '~/lib/utils'

/** A connection test's outcome. */
export type ProviderTestResult = { ok: boolean; message: string }

/**
 * Provider controls own no settings transport; setup and settings supply their saved values and actions. The test runs
 * against the saved connection; `testBlocked` says why it can't yet (turned off, unsaved changes) and disables it.
 */
export function ProviderConnectionFields({ definition, value, onChange, credential, signInApi, testing, result, onTest, testBlocked = null, disabled = false }: {
  definition: ProviderDefinition
  value: ProviderSettingsEntry
  onChange: (patch: Partial<ProviderSettingsEntry>) => void
  credential: Omit<CredentialInputProps, 'id' | 'label'>
  signInApi: ProviderSignInApi
  testing: boolean
  result: ProviderTestResult | null
  onTest: () => void
  testBlocked?: string | null
  disabled?: boolean
}) {
  const signedIn = Boolean(definition.signIn) && value.auth === 'sign-in'
  return <div className="space-y-5">
    {definition.signIn ? <AuthModeRow def={definition} entry={value} disabled={disabled} onChange={(auth) => onChange({ auth })} /> : null}
    {signedIn ? <SignInRows def={definition} api={signInApi} disabled={disabled} onSignedIn={() => onChange({ auth: 'sign-in' })} /> : <FormField label={definition.apiKey === 'optional' ? 'API key (optional)' : 'API key'} htmlFor={`${definition.id}-credential`}>
      <CredentialInput {...credential} id={`${definition.id}-credential`} label={`${definition.label} API key`} disabled={disabled || credential.disabled} />
    </FormField>}
    {!(signedIn && definition.signIn?.baseUrl) ? <FormField label="API base URL" htmlFor={`${definition.id}-url`}><Input id={`${definition.id}-url`} className="h-11 text-base" type="url" value={value.baseUrl} disabled={disabled} onChange={(event) => onChange({ baseUrl: event.target.value })} /></FormField> : null}
    <FormField label="Takes pictures" htmlFor={`${definition.id}-images`} hint="Automatic asks the server's model list (most OpenAI-compatible servers, like vLLM or LM Studio, do not say). Choose Yes when its model reads images: the agents then see the pictures you attach and the renders they look at.">
      <Select id={`${definition.id}-images`} className="h-11 text-base" value={value.images ?? 'auto'} disabled={disabled} onChange={(event) => onChange({ images: event.target.value as 'auto' | 'yes' | 'no' })}>
        <option value="auto">Automatic</option><option value="yes">Yes</option><option value="no">No</option>
      </Select>
    </FormField>
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
      <Button className="h-11 text-base" variant="outline" disabled={disabled || testing || Boolean(testBlocked)} title={testBlocked ?? 'Test the saved connection'} onClick={onTest}>
        {testing ? <LoaderCircle className="size-4 animate-spin" /> : <PlugZap className="size-4" />}{testing ? 'Testing…' : 'Test connection'}
      </Button>
      {testBlocked ? <p className="text-sm text-muted-foreground">{testBlocked}</p>
        : result && !testing ? <p role="status" className={cn('flex min-w-0 items-center gap-1.5 text-sm', result.ok ? 'text-emerald-600 dark:text-emerald-400' : 'text-destructive')}>
            {result.ok ? <CircleCheck className="size-4 shrink-0" /> : <CircleX className="size-4 shrink-0" />}<span className="min-w-0 break-words">{result.message}</span>
          </p>
        : <p className="text-sm text-muted-foreground">Tests the saved connection.</p>}
    </div>
  </div>
}

/** Scheduling preferences are separate from the connection required by runtime setup. */
export function ProviderConcurrencyFields({ definition, value, onChange, policies, disabled = false }: {
  definition: ProviderDefinition
  value: ProviderSettingsEntry
  onChange: (patch: Partial<ProviderSettingsEntry>) => void
  policies: AppPolicies
  disabled?: boolean
}) {
  if (definition.concurrency.mode === 'model') {
    return (
      <FormField
        label="Concurrency"
        hint={definition.concurrency.locked ?? 'Managed per model from gateway /v1/models metadata and live backend pool size.'}
      >
        <p className="text-small text-muted-foreground">
          Automatic per selected model — each agent&apos;s model uses its own slot limit from <span className="font-mono">/v1/models</span> metadata (scaled by <span className="font-mono">x-llm-gate-pool-size</span>), not one global cap.
        </p>
      </FormField>
    )
  }
  const concurrency = providerConcurrency(definition, value, policies)
  const locked = definition.concurrency.locked
  return <div className="space-y-5">
    <FormField label="Parallel requests" hint={locked ?? (concurrency.parallel ? 'Requests can run at the same time up to the configured limit.' : 'Requests wait their turn in the queue.')}>
      <Switch aria-label={`Parallel requests for ${definition.label}`} checked={concurrency.parallel} disabled={disabled || Boolean(locked)} onCheckedChange={(parallel) => onChange({ parallel })} />
    </FormField>
    {concurrency.parallel && !locked ? <FormField label="Maximum concurrent requests" htmlFor={`${definition.id}-parallel-limit`}><NumberBox id={`${definition.id}-parallel-limit`} ariaLabel="Maximum concurrent requests" className="h-11 text-base" integer min={policies.validation.providerParallel.min} max={policies.validation.providerParallel.max} value={value.maxParallel} disabled={disabled} onCommit={(maxParallel) => onChange({ maxParallel })} /></FormField> : null}
  </div>
}

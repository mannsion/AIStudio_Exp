import { Check, Copy, ExternalLink, LoaderCircle } from 'lucide-react'
import { useState } from 'react'
import { useNow } from '~/lib/hooks/use-now'
import { FormField } from '~/components/forms/field'
import { Button } from '~/components/ui/button'
import type { ProviderSettingsEntry } from '~/lib/app-settings'
import {
  type ProviderDefinition,
} from '~/lib/providers'
import { inProgress, useProviderSignIn, type ProviderSignInApi } from '~/hooks/use-provider-sign-in'
export { useSignInStatus, signInStatusText } from '~/hooks/use-provider-sign-in'
import { cn } from '~/lib/utils'
import { usePolicies } from '~/lib/policies/context'

/**
 * Account sign-in for providers that offer it (xAI, OpenAI): choose between
 * the API key and the account, and sign in with a device code that works
 * headless — open the link on any device, enter the code, approve. The token
 * stays in the global private secrets file and renews itself on the server.
 */
export function AuthModeRow({ def, entry, onChange, disabled = false }: { def: ProviderDefinition; entry: ProviderSettingsEntry; onChange: (auth: ProviderSettingsEntry['auth']) => void; disabled?: boolean }) {
  const modes: { id: ProviderSettingsEntry['auth']; label: string }[] = [{ id: 'api-key', label: 'API key' }, { id: 'sign-in', label: 'Account sign-in' }]
  return (
    <FormField label="Authentication" hint={entry.auth === 'sign-in' ? `${def.signIn!.label}; uses your subscription instead of API billing.` : 'A key from the provider\'s console, billed per use.'}>
      <div role="radiogroup" aria-label={`${def.label} authentication`} className="flex flex-wrap gap-1 rounded-md border border-border p-1 text-base">
        {modes.map((mode) => (
          <button key={mode.id} type="button" role="radio" aria-checked={entry.auth === mode.id} disabled={disabled} onClick={() => onChange(mode.id)}
            className={cn('min-h-11 flex-1 rounded px-3 py-2', entry.auth === mode.id ? 'bg-accent text-accent-foreground' : 'text-muted-foreground hover:text-foreground')}>
            {mode.label}
          </button>
        ))}
      </div>
    </FormField>
  )
}

function CopyButton({ text, label }: { text: string; label: string }) {
  const policies = usePolicies()
  const [copied, setCopied] = useState(false)
  return (
    <Button size="icon-sm" variant="ghost" aria-label={label} title={label} onClick={() => {
      void navigator.clipboard?.writeText(text).then(() => {
        setCopied(true)
        setTimeout(() => setCopied(false), policies.ui.clipboardFeedbackMs)
      }).catch(() => {})
    }}>
      {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
    </Button>
  )
}

function countdown(ms: number): string {
  const seconds = Math.max(0, Math.round(ms / 1000))
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`
}

export function SignInRows({ def, onSignedIn, api, disabled = false }: { def: ProviderDefinition; onSignedIn?: () => void; api?: ProviderSignInApi; disabled?: boolean }) {
  const { status, busy, error, start, cancel, signOut } = useProviderSignIn(def, onSignedIn, api)
  const data = status.data
  const login = data?.login ?? null
  const waiting = inProgress(data)
  const now = useNow(waiting)

  let description: string
  if (waiting) description = login?.phase === 'starting' ? `Asking ${def.label} for a sign-in code…` : 'Open the link on any device, enter the code and approve. This page notices by itself.'
  else if (data?.signedIn) description = `Signed in${data.account ? ` as ${data.account}` : ''}. The token renews itself and stays in this machine's private secrets file; settings exports exclude it.`
  else if (login?.phase === 'failed') description = `Sign-in failed: ${login.error ?? 'unknown error'}`
  else if (login?.phase === 'cancelled') description = 'Sign-in cancelled.'
  else description = 'Not signed in. Signing in shows a code to enter on the provider\'s site, from any device.'

  return (
    <FormField label="Account" hint={error ?? description}>
      <div className="flex flex-col items-stretch gap-2 lg:items-end">
        {waiting && login?.phase === 'waiting' && login.userCode && login.verificationUri
          ? <div className="w-full max-w-sm space-y-2 rounded-md border border-border bg-muted/30 p-3">
              <div className="flex items-center gap-2">
                <span className="flex-1 font-mono text-lg tracking-widest select-all">{login.userCode}</span>
                <CopyButton text={login.userCode} label="Copy the code" />
              </div>
              <div className="flex items-center gap-2 text-small">
                <a href={login.verificationUri} target="_blank" rel="noreferrer" className="min-w-0 flex-1 truncate text-primary underline-offset-2 hover:underline" title={login.verificationUri}>
                  {login.verificationUri}
                </a>
                <ExternalLink className="size-3.5 shrink-0 text-muted-foreground" />
                <CopyButton text={login.verificationUri} label="Copy the link" />
              </div>
              <p className="flex items-center gap-1.5 text-small text-muted-foreground">
                <LoaderCircle className="size-3 animate-spin" />
                Waiting for approval{login.expiresAt ? ` · code expires in ${countdown(login.expiresAt - now)}` : ''}
              </p>
            </div>
          : null}
        <div className="flex justify-end gap-2">
          {waiting
            ? <Button className="h-11 text-base" variant="outline" disabled={disabled || busy} onClick={() => void cancel()}>Cancel</Button>
            : <>
                {data?.signedIn ? <Button className="h-11 text-base" variant="ghost" disabled={disabled || busy} onClick={() => void signOut()}>Sign out</Button> : null}
                <Button className="h-11 text-base" variant={data?.signedIn ? 'outline' : 'default'} disabled={disabled || busy || !data} onClick={() => void start()}>
                  {data?.signedIn ? 'Sign in again' : def.signIn!.label}
                </Button>
              </>}
        </div>
      </div>
    </FormField>
  )
}

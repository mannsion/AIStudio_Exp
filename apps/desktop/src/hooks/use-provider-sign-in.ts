import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { cancelProviderSignIn, getProviderSignIn, signOutProvider, startProviderSignIn, type ProviderDefinition, type SignInStatus } from '~/lib/providers'
import { resources } from '~/lib/events/resources'
import { APP_SCOPE } from '~/lib/query-scope'
import { errorMessage } from '~/lib/format'

export type ProviderSignInApi = {
  scope: string
  status: (provider: string) => Promise<SignInStatus>
  start: (provider: string) => Promise<SignInStatus>
  cancel: (provider: string) => Promise<SignInStatus>
  signOut: (provider: string) => Promise<SignInStatus>
}
export const providerSignInApi: ProviderSignInApi = {
  scope: 'settings',
  status: (provider) => getProviderSignIn({ data: { provider } }),
  start: (provider) => startProviderSignIn({ data: { provider } }),
  cancel: (provider) => cancelProviderSignIn({ data: { provider } }),
  signOut: (provider) => signOutProvider({ data: { provider } }),
}
const signInKey = (provider: string, scope: string) => ['provider-sign-in', scope, provider]

export function inProgress(status: SignInStatus | undefined): boolean {
  const phase = status?.login?.phase
  return phase === 'starting' || phase === 'waiting'
}

export function useSignInStatus(def: ProviderDefinition, api: ProviderSignInApi = providerSignInApi) {
  return useQuery({
    queryKey: signInKey(def.id, api.scope),
    queryFn: () => api.status(def.id),
    enabled: Boolean(def.signIn),
    meta: { ...APP_SCOPE, reads: [resources.signIn(def.id)] },
  })
}

/** The header line's credential part for a provider set to its sign-in. */
export function signInStatusText(status: SignInStatus | undefined): string {
  if (!status) return 'checking…'
  if (inProgress(status)) return 'signing in…'
  return status.signedIn ? `signed in${status.account ? ` · ${status.account}` : ''}` : 'not signed in'
}


/** Sign-in state/API adapter shared by runtime setup and provider settings. */
export function useProviderSignIn(def: ProviderDefinition, onSignedIn?: () => void, api: ProviderSignInApi = providerSignInApi) {
  const queryClient = useQueryClient()
  const status = useSignInStatus(def, api)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const data = status.data
  const login = data?.login ?? null

  // Announce a finished sign-in once (the form then keeps "Account sign-in" and the model lists refresh).
  const announced = useRef<number | null>(null)
  useEffect(() => {
    if (login?.phase !== 'done' || announced.current === login.startedAt) return
    announced.current = login.startedAt
    void queryClient.invalidateQueries({ queryKey: ['provider-models', def.id] })
    void queryClient.invalidateQueries({ queryKey: ['setup'] })
    onSignedIn?.()
  }, [login?.phase, login?.startedAt, def.id, onSignedIn, queryClient])

  async function act(operation: (provider: string) => Promise<SignInStatus>) {
    setBusy(true)
    setError(null)
    try {
      queryClient.setQueryData(signInKey(def.id, api.scope), await operation(def.id))
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      setBusy(false)
    }
  }


  return { status, busy, error, start: () => act(api.start), cancel: () => act(api.cancel), signOut: () => act(api.signOut) }
}

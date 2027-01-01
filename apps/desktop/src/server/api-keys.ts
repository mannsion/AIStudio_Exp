import { effectiveProvider, effectiveProviderSettings } from '~/lib/providers'
import { readSecret } from '~/lib/secrets-store'
import { catalogFromDocuments, type AppCatalog } from '../lib/catalog/schema'
import { policiesFromDocuments } from '../lib/policies/schema'
import { parseAppSettings, type AppSettings } from '../lib/app-settings'
import { settingsEngine } from './settings-engine/service'
import { signIns } from './providers/sign-in'

export type ProviderApiKey =
  | { ok: true; apiKey: string | null }
  | { ok: false; error: string }

/**
 * THE single place the engine resolves a provider's credential: the signed-in
 * account's access token when the provider is set to its sign-in (renewed as
 * needed), else the literal API key in the global private secrets (a provider with an optional key resolves null when none is saved; a saved key is always returned). Environment variables
 * and variable expressions are never credential sources.
 */
export function createProviderCredentialResolver(deps: {
  configuration: () => Promise<{ catalog: AppCatalog; settings: AppSettings }>
  secret: (id: string) => Promise<string | undefined>
  signIn: (provider: string) => Promise<string>
}) {
return async (providerId: string): Promise<ProviderApiKey> => {
  const { catalog, settings } = await deps.configuration()
  const provider = effectiveProvider(providerId, catalog, settings)
  if (!provider) return { ok: false, error: `unknown provider "${providerId}"` }
  if (provider.signIn && effectiveProviderSettings(providerId, settings)?.auth === 'sign-in') {
    try {
      return { ok: true, apiKey: await deps.signIn(providerId) }
    } catch (error) {
      return { ok: false, error: error instanceof Error ? error.message : String(error) }
    }
  }

  const key = await deps.secret(provider.secretId)
  if (key) return { ok: true, apiKey: key }
  if (provider.apiKey === 'optional') return { ok: true, apiKey: null }
  return {
    ok: false,
    error: `${provider.label} needs an API key. Save it in AI Providers.`,
  }
}
}

export const getProviderApiKey = createProviderCredentialResolver({
  configuration: async () => {
    const documents = await settingsEngine.snapshot('global')
    const catalog = catalogFromDocuments(documents)
    return { catalog, settings: parseAppSettings(documents.find((item) => item.id === 'app/settings')?.value, catalog, policiesFromDocuments(documents)) }
  },
  secret: readSecret,
  signIn: (provider) => signIns.accessToken(provider),
})

/** Like `getProviderApiKey`, but throws — for engine code paths. */
export async function requireProviderApiKey(
  providerId: string,
): Promise<string | null> {
  const result = await getProviderApiKey(providerId)
  if (!result.ok) throw new Error(result.error)
  return result.apiKey
}

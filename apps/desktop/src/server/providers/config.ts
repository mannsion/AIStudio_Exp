import { effectiveProvider, effectiveProviderSettings, providerApi } from '../../lib/providers'
import type { AppCatalog } from '../../lib/catalog/schema'
import type { AppSettings } from '../../lib/app-settings'
import { readSettings } from '../settings-store'
import { readCatalog } from '../catalog/store'

export function resolveEffectiveProviderConfig(providerId: string, catalog: AppCatalog, settings: AppSettings, baseUrlOverride?: string) {
  const definition = effectiveProvider(providerId, catalog, settings)
  if (!definition) throw new Error(`Unknown provider "${providerId}".`)
  const entry = effectiveProviderSettings(providerId, settings)
  const baseUrl = baseUrlOverride?.trim() || entry?.baseUrl.trim() || definition.defaultBaseUrl
  if (!baseUrl) throw new Error(`Set a base URL for ${definition.label}.`)
  const url = new URL(baseUrl)
  if (!['http:', 'https:'].includes(url.protocol)) throw new Error('Provider URL must use HTTP or HTTPS.')
  return { definition, baseUrl, enabled: entry?.enabled ?? false, auth: definition.signIn && entry?.auth === 'sign-in' ? 'sign-in' as const : 'api-key' as const }
}

export function resolveProviderAccess(providerId: string, catalog: AppCatalog, settings: AppSettings, baseUrlOverride?: string) {
  const config = resolveEffectiveProviderConfig(providerId, catalog, settings, baseUrlOverride)
  const signIn = config.auth === 'sign-in' ? config.definition.signIn : undefined
  return { ...config, baseUrl: signIn?.baseUrl ?? config.baseUrl, api: providerApi(config.definition, config) }
}

export async function getEffectiveProviderConfig(providerId: string, baseUrlOverride?: string) {
  const [catalog, settings] = await Promise.all([readCatalog(), readSettings()])
  return resolveEffectiveProviderConfig(providerId, catalog, settings, baseUrlOverride)
}

/**
 * How requests reach a provider right now: with an API key at its base URL,
 * or signed in with the account, which may use another endpoint and API shape
 * (OpenAI's ChatGPT sign-in talks to the Codex endpoint).
 */
export async function getProviderAccess(providerId: string, baseUrlOverride?: string) {
  const [catalog, settings] = await Promise.all([readCatalog(), readSettings()])
  return resolveProviderAccess(providerId, catalog, settings, baseUrlOverride)
}

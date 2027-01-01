import { createServerFn } from '@tanstack/react-start'
import type { AppCatalog } from '../catalog/schema'
import type { CustomProviderEntry, ProviderSettingsEntry } from '../app-settings'
import type { AppPolicies } from '../policies/schema'
import type {
  ProviderApi,
  ProviderDefinition,
  ProviderModel,
  SignInStatus,
} from './types'

export type { ProviderApi, ProviderDefinition, ProviderModel, ProviderSignIn, SignInLogin, SignInStatus } from './types'

/** API dialects are implemented adapters; declarations and availability come from the app/catalog settings. */
export function providerApi(def: ProviderDefinition, entry?: { auth?: 'api-key' | 'sign-in' }): ProviderApi {
  return (entry?.auth === 'sign-in' ? def.signIn?.runtimeApi : undefined) ?? def.runtimeApi
}

export function providerConcurrency(def: ProviderDefinition, entry: { parallel?: boolean; maxParallel?: number } | undefined, policies: AppPolicies): { parallel: boolean; maxParallel: number } {
  const parallel = def.concurrency.locked ? def.concurrency.parallel : entry?.parallel ?? def.concurrency.parallel
  const requested = def.concurrency.locked ? def.concurrency.maxParallel : entry?.maxParallel ?? def.concurrency.maxParallel
  const bounds = policies.validation.providerParallel
  return { parallel, maxParallel: parallel ? Math.min(bounds.max, Math.max(bounds.min, Math.round(requested))) : 1 }
}

export function getProvider(id: string, catalog: AppCatalog): ProviderDefinition | undefined {
  return catalog.providers.find((provider) => provider.id === id)
}

/** One custom endpoint as an ordinary provider definition: the same shape every picker, test and proxy push already takes. */
export function customProviderDefinition(entry: CustomProviderEntry): ProviderDefinition {
  return {
    id: entry.id,
    label: entry.label,
    description: entry.baseUrl || 'no address yet',
    secretId: `providers.${entry.id}.apiKey`,
    defaultBaseUrl: entry.baseUrl,
    // configured model ids act as the list when `models === 'typed'` and as fallback ids if listing is unreachable
    fallbackModelIds: [...entry.modelIds],
    runtimeApi: entry.runtimeApi,
    ...(entry.reasoning ? { reasoningModelPattern: '.' } : {}),
    apiKey: entry.apiKey,
    concurrency: { parallel: entry.parallel, maxParallel: entry.maxParallel },
  }
}

/**
 * Every provider this workspace has: the shipped ones from the catalog, then the endpoints the user added. The one list every
 * picker, test, settings page and proxy push reads, so a custom endpoint is a provider everywhere or nowhere.
 */
export function effectiveProviders(catalog: AppCatalog, settings: { customProviders?: readonly CustomProviderEntry[] } | null | undefined): ProviderDefinition[] {
  return [...catalog.providers, ...(settings?.customProviders ?? []).map(customProviderDefinition)]
}

/** A provider by id, custom endpoints included. */
export function effectiveProvider(id: string, catalog: AppCatalog, settings: { customProviders?: readonly CustomProviderEntry[] } | null | undefined): ProviderDefinition | undefined {
  return effectiveProviders(catalog, settings).find((provider) => provider.id === id)
}

/** A custom endpoint entry by id, or undefined for shipped or unknown providers. */
export function customProviderEntry(id: string, settings: { customProviders?: readonly CustomProviderEntry[] } | null | undefined): CustomProviderEntry | undefined {
  return settings?.customProviders?.find((entry) => entry.id === id)
}

/** A custom endpoint's settings entry, in the shape the shipped providers' settings use. */
export function customProviderSettings(entry: CustomProviderEntry): ProviderSettingsEntry {
  return { enabled: entry.enabled, baseUrl: entry.baseUrl, parallel: entry.parallel, maxParallel: entry.maxParallel, auth: 'api-key', ...(entry.images ? { images: entry.images } : {}) }
}

/** A provider's settings entry, whether shipped (`settings.providers`) or custom (`settings.customProviders`). */
export function effectiveProviderSettings(
  id: string,
  settings: { providers?: Record<string, ProviderSettingsEntry>; customProviders?: readonly CustomProviderEntry[] } | null | undefined,
): ProviderSettingsEntry | undefined {
  if (!settings) return undefined
  if (settings.providers && Object.hasOwn(settings.providers, id)) return settings.providers[id]
  const custom = customProviderEntry(id, settings)
  return custom ? customProviderSettings(custom) : undefined
}
export type ListModelsResult =
  | { ok: true; models: ProviderModel[]; poolSize?: number }
  | { ok: false; error: string }

export type TestResult =
  | { ok: true; models: number; poolSize?: number }
  | { ok: false; error: string }

/** The provider's models, listed through the AI proxy (`baseUrl` tries an address not saved yet). */
export const listProviderModels = createServerFn({ method: 'POST' })
  .validator((data: { provider: string; baseUrl?: string }) => data)
  .handler(async ({ data }): Promise<ListModelsResult> => (await import('~/server/providers/connection')).providerConnections.list(data.provider, data.baseUrl))

export const testProviderConnection = createServerFn({ method: 'POST' })
  .validator((data: { provider: string; baseUrl?: string }) => data)
  .handler(async ({ data }): Promise<TestResult> => (await import('~/server/providers/connection')).providerConnections.test(data.provider, data.baseUrl))

/** Tests a judge (a decision provider) by asking it one question with a known answer, the way the engine asks. */
export const testJudgeConnection = createServerFn({ method: 'POST' })
  .validator((data: { judge: string }) => {
    if (typeof data?.judge !== 'string') throw new Error('Choose a judge.')
    return { judge: data.judge }
  })
  .handler(async ({ data }) => (await import('~/server/judges/connection')).testJudgeConnection(data.judge))

/** Tests a sound provider by listing its models through Conductor's relay. */
export const testSoundConnection = createServerFn({ method: 'POST' })
  .validator((data: { sound: string }) => {
    if (typeof data?.sound !== 'string') throw new Error('Choose a sound provider.')
    return { sound: data.sound }
  })
  .handler(async ({ data }) => (await import('~/server/sound/connection')).testSoundConnection(data.sound))

export const listSoundModels = createServerFn({ method: 'POST' })
  .validator((data: { sound: string }) => {
    if (typeof data?.sound !== 'string') throw new Error('Choose a sound provider.')
    return { sound: data.sound }
  })
  .handler(async ({ data }): Promise<ListModelsResult> => (await import('~/server/sound/connection')).listSoundModels(data.sound))

/**
 * Account sign-in (providers with `signIn`): status, start a device-code login,
 * cancel it, sign out. Tokens stay on the server; the UI sees only the code to
 * enter, the link, the account and when the token expires.
 */
const providerOnly = (data: { provider: string }) => {
  if (typeof data?.provider !== 'string') throw new Error('Choose a provider.')
  return { provider: data.provider }
}

export const getProviderSignIn = createServerFn({ method: 'POST' })
  .validator(providerOnly)
  .handler(async ({ data }): Promise<SignInStatus> => (await import('~/server/providers/sign-in')).signIns.status(data.provider))

export const startProviderSignIn = createServerFn({ method: 'POST' })
  .validator(providerOnly)
  .handler(async ({ data }): Promise<SignInStatus> => (await import('~/server/providers/sign-in')).signIns.start(data.provider))

export const cancelProviderSignIn = createServerFn({ method: 'POST' })
  .validator(providerOnly)
  .handler(async ({ data }): Promise<SignInStatus> => {
    const { signIns } = await import('~/server/providers/sign-in')
    signIns.cancel(data.provider)
    return await signIns.status(data.provider)
  })

export const signOutProvider = createServerFn({ method: 'POST' })
  .validator(providerOnly)
  .handler(async ({ data }): Promise<SignInStatus> => {
    const { signIns } = await import('~/server/providers/sign-in')
    await signIns.signOut(data.provider)
    return await signIns.status(data.provider)
  })

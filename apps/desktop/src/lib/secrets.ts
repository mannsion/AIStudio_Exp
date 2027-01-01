import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import { validateSecretId, validateSecretValue } from './secrets/validation'
import { desktopBootstrap } from './policies/bootstrap'
import { APP_SCOPE } from '~/lib/query-scope'

export const LLM_GATE_API_KEY = 'providers.llm-gate.apiKey'
export const VENICE_API_KEY = 'providers.venice.apiKey'
export const META_API_KEY = 'providers.meta.apiKey'
export const DEEPSEEK_API_KEY = 'providers.deepseek.apiKey'
export const CEREBRAS_API_KEY = 'providers.cerebras.apiKey'
export const GOOGLE_API_KEY = 'providers.google.apiKey'
export const OPENAI_API_KEY = 'providers.openai.apiKey'
export const OPENROUTER_API_KEY = 'providers.openrouter.apiKey'
export const XAI_API_KEY = 'providers.xai.apiKey'
/** Judges (decision providers) keep their keys under their own prefix, so a judge is never read as a chat provider's credential. */
export const TYPESAFE_API_KEY = 'judges.typesafe.apiKey'
export const SYSTEMONE_CUSTOM_API_KEY = 'judges.systemone-custom.apiKey'
/** Sound providers keep their keys under their own prefix, like judges. */
export const ELEVENLABS_API_KEY = 'sound.elevenlabs.apiKey'

export type SecretStatus = {
  set: boolean
  preview: string
  source: 'stored'
}

export const getSecretStatus = createServerFn({ method: 'POST' })
  .validator((ids: string[]) => {
    if (!Array.isArray(ids) || ids.length > desktopBootstrap.secrets.entries) throw new Error(`Choose at most ${desktopBootstrap.secrets.entries} secret identifiers.`)
    return ids.map(validateSecretId)
  })
  .handler(
    async ({ data: ids }): Promise<Record<string, SecretStatus>> => {
      const { readStore, maskSecret } = await import(
        '~/lib/secrets-store'
      )
      const store = await readStore()
      const result: Record<string, SecretStatus> = {}
      for (const id of ids) {
        const raw = store.secrets[id]
        result[id] = { set: Boolean(raw), preview: raw ? maskSecret(raw) : '', source: 'stored' }
      }
      return result
    },
  )

export const setSecret = createServerFn({ method: 'POST' })
  .validator((data: { id: string; value: string }) => ({ id: validateSecretId(data.id), value: validateSecretValue(data.value).trim() }))
  .handler(async ({ data }) => {
    const { updateStore } = await import('~/lib/secrets-store')
    await updateStore((store) => {
      if (data.value) store.secrets[data.id] = data.value
      else delete store.secrets[data.id]
      return store
    })
    return { ok: true as const }
  })

export const clearSecret = createServerFn({ method: 'POST' })
  .validator((data: { id: string }) => ({ id: validateSecretId(data.id) }))
  .handler(async ({ data }) => {
    const { updateStore } = await import('~/lib/secrets-store')
    await updateStore((store) => {
      delete store.secrets[data.id]
      return store
    })
    return { ok: true as const }
  })

export function secretStatusQuery(ids: string[]) {
  return queryOptions({
    queryKey: ['secret-status', ids.join(',')], meta: { ...APP_SCOPE, reads: [resources.files('global', 'private/')] },
    queryFn: () => getSecretStatus({ data: ids }),
  })
}

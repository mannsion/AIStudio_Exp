import { Hono } from 'hono'
import type { AiProviderInput, AiProviderPatch, AssistantSettingsInput } from './contract.ts'
import { AiInputError, type AiService } from './ai.ts'

async function bodyOf<T>(request: Request, what: string): Promise<T> {
  const body = await request.json().catch(() => null)
  if (!body || typeof body !== 'object' || Array.isArray(body)) throw new AiInputError(`${what} must be a JSON object.`)
  return body as T
}

/** `/api/ai/*`: the AI providers and the model assistant's settings (mounted by `createApp`, behind its auth guards). Responses never carry a key or token. */
export function aiRoutes(ai: AiService): Hono {
  const routes = new Hono()
  routes.get('/', (c) => c.json(ai.settings()))
  routes.put('/assistant', async (c) => c.json(await ai.updateAssistant(await bodyOf<AssistantSettingsInput>(c.req.raw, 'The assistant settings'))))
  routes.post('/providers', async (c) => c.json(await ai.addProvider(await bodyOf<AiProviderInput>(c.req.raw, 'The provider')), 201))
  routes.put('/providers/:id', async (c) => c.json(await ai.updateProvider(c.req.param('id'), await bodyOf<AiProviderPatch>(c.req.raw, 'The provider patch'))))
  routes.delete('/providers/:id', async (c) => {
    await ai.removeProvider(c.req.param('id'))
    return c.json({ ok: true })
  })
  routes.get('/providers/:id/models', async (c) => c.json(await ai.models(c.req.param('id'), c.req.raw.signal)))
  routes.post('/providers/:id/test', async (c) => c.json(await ai.test(c.req.param('id'), c.req.raw.signal)))
  routes.post('/providers/:id/signin', async (c) => c.json(await ai.startSignIn(c.req.param('id'))))
  routes.delete('/providers/:id/signin', async (c) => c.json(await ai.endSignIn(c.req.param('id'))))
  return routes
}

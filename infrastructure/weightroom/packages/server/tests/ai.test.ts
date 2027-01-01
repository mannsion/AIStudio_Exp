import { tmpdir } from 'node:os'
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals, assertFalse } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { createServer } from '../src/server.ts'
import type { AiProvider, AiSettings, AiTestResult, Health } from '../src/contract.ts'
import type { Job } from '../../core/src/types.ts'
import { fakeHuggingFace, until, withServer } from './helpers.ts'

/**
 * AI providers and the model assistant's gating: secrets never leave the server, the assistant is off until it is
 * switched on in the settings, and no provider is called while it is off. Providers are fakes (a stubbed `fetch`).
 */

const KEY = 'sk-very-secret-key-123456'

async function call<T>(url: string, token: string, method: string, path: string, body?: unknown): Promise<{ status: number; json: T; text: string }> {
  const response = await fetch(`${url}${path}`, {
    method,
    headers: { authorization: `Bearer ${token}`, origin: url, 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  const text = await response.text()
  let json: unknown = null
  try {
    json = JSON.parse(text)
  } catch { /* not JSON */ }
  return { status: response.status, json: json as T, text }
}

test('AI providers: a key is stored in the private secrets file and never appears in any API answer or the settings file', async () => {
  const seen: { url: string; auth: string | null }[] = []
  const aiFetch: typeof fetch = (input, init) => {
    const request = new Request(input, init)
    seen.push({ url: request.url, auth: request.headers.get('authorization') })
    // a server that echoes the credential it was given in its error
    if (request.url.endsWith('/bad/models')) return Promise.resolve(new Response(JSON.stringify({ error: { message: `Incorrect API key provided: ${KEY}` } }), { status: 401 }))
    return Promise.resolve(Response.json({ data: [{ id: 'deepseek-v4.1' }, { id: 'deepseek-chat' }] }))
  }
  await withServer(async ({ url, token, home }) => {
    // every known provider is listed up front, none configured; there is no add step for them
    const initial = await call<AiSettings>(url, token, 'GET', '/api/ai')
    assertEquals(initial.json.providers.map((provider) => [provider.id, provider.configured, provider.account !== null]), [['openai', false, true], ['xai', false, true], ['meta', false, false], ['deepseek', false, false]])
    assertEquals((await call(url, token, 'POST', '/api/ai/providers', { kind: 'deepseek', apiKey: KEY })).status, 400)
    assertEquals((await call(url, token, 'PUT', '/api/ai/providers/deepseek', { auth: 'account' })).status, 400)
    assertEquals((await call(url, token, 'DELETE', '/api/ai/providers/deepseek')).status, 400)
    const added = await call<AiProvider>(url, token, 'PUT', '/api/ai/providers/deepseek', { apiKey: KEY })
    assertEquals([added.json.keySet, added.json.configured, added.json.using, added.json.baseUrl, added.json.enabled], [true, true, 'key', 'https://api.deepseek.com', true])
    assertFalse(added.text.includes(KEY))

    const settings = await call<AiSettings>(url, token, 'GET', '/api/ai')
    assertFalse(settings.text.includes(KEY))
    assertEquals(settings.json.assistant.enabled, false)
    assertEquals(settings.json.providers.map((provider) => provider.kind), ['openai', 'xai', 'meta', 'deepseek'])
    assert(!('apiKey' in settings.json.providers[3]))

    // the models come from the provider, with the key, to its own origin
    const models = await call<{ models: string[] }>(url, token, 'GET', `/api/ai/providers/${added.json.id}/models`)
    assertEquals(models.json.models, ['deepseek-chat', 'deepseek-v4.1'])
    assertEquals(seen.at(-1), { url: 'https://api.deepseek.com/models', auth: `Bearer ${KEY}` })
    const tested = await call<AiTestResult>(url, token, 'POST', `/api/ai/providers/${added.json.id}/test`)
    assertEquals(tested.json, { ok: true, models: 2 })

    // the file with the key is private; the settings file holds none
    const secrets = join(home, 'state', 'ai-secrets.json')
    assert((await readFile(secrets, 'utf8')).includes(KEY))
    if ((process.platform === 'win32' ? 'windows' : process.platform) !== 'windows') assertEquals((await stat(secrets)).mode! & 0o777, 0o600)
    assertFalse((await readFile(join(home, 'state', 'ai.json'), 'utf8')).includes(KEY))

    // a failing provider that echoes the key does not leak it through the test
    const bad = await call<AiProvider>(url, token, 'POST', '/api/ai/providers', { kind: 'custom', baseUrl: 'http://provider.invalid/bad', apiKey: KEY })
    const failed = await call<AiTestResult>(url, token, 'POST', `/api/ai/providers/${bad.json.id}/test`)
    assertEquals(failed.json.ok, false)
    assertFalse(failed.text.includes(KEY))

    // replacing and clearing a key; removing the provider erases it
    const cleared = await call<AiProvider>(url, token, 'PUT', `/api/ai/providers/${added.json.id}`, { apiKey: null })
    assertEquals(cleared.json.keySet, false)
    assertEquals((JSON.parse(await readFile(secrets, 'utf8')) as Record<string, { apiKey?: string }>)[added.json.id]?.apiKey, undefined)
    await call(url, token, 'DELETE', `/api/ai/providers/${bad.json.id}`)
    assertFalse((await readFile(secrets, 'utf8')).includes(KEY))
    assertEquals((await call<AiSettings>(url, token, 'GET', '/api/ai')).json.providers.length, 4)

    // input is checked
    assertEquals((await call(url, token, 'POST', '/api/ai/providers', { kind: 'nonsense' })).status, 400)
    assertEquals((await call(url, token, 'POST', '/api/ai/providers', { kind: 'custom', baseUrl: 'ftp://x' })).status, 400)
    assertEquals((await call(url, token, 'PUT', '/api/ai/providers/missing', { enabled: false })).status, 404)
  }, { aiFetch })
})

test('the assistant is off by default: nothing is learned and no provider is called until it is switched on, and off again stops it', async () => {
  const calls = { provider: 0, learned: 0 }
  const profile = { schema: 1, model: 'stub', at: new Date().toISOString(), inputs: 'x', summary: 'Stubbed.' }
  const stub: typeof fetch = () => {
    calls.provider++
    return Promise.resolve(Response.json({ data: [{ id: 'm', context_length: 65536 }] }))
  }
  await withServer(async ({ url, token }) => {
    const health = async () => (await call<Health>(url, token, 'GET', '/api/health')).json.assistant

    // off: installing a model queues no learn job; forcing one is a 409
    assertFalse(await health())
    const job = (await call<Job>(url, token, 'POST', '/api/downloads', { ref: 'hf:stabilityai/sdxl-vae' })).json
    const done = await until(async () => {
      const current = (await call<Job>(url, token, 'GET', `/api/jobs/${job.id}`)).json
      return current.state === 'done' ? current : null
    })
    assertEquals((await call<Job[]>(url, token, 'GET', '/api/jobs?type=learn')).json.length, 0)
    assertEquals((await call(url, token, 'POST', '/api/learn')).status, 409)
    assertEquals((await call(url, token, 'POST', `/api/models/${done.modelIds[0]}/learn`)).status, 409)
    assertEquals((await call<{ learning: { state: string } }>(url, token, 'GET', `/api/models/${done.modelIds[0]}`)).json.learning.state, 'off')
    assertEquals(calls, { provider: 0, learned: 0 })

    // switching on needs a provider and a model
    assertEquals((await call(url, token, 'PUT', '/api/ai/assistant', { enabled: true })).status, 400)
    const provider = (await call<AiProvider>(url, token, 'POST', '/api/ai/providers', { kind: 'custom', baseUrl: 'http://llm.invalid/v1' })).json
    assertEquals((await call(url, token, 'PUT', '/api/ai/assistant', { providerId: 'nope' })).status, 404)
    assertEquals((await call(url, token, 'PUT', '/api/ai/assistant', { bounds: { attempts: 0 } })).status, 400)
    const on = await call<AiSettings>(url, token, 'PUT', '/api/ai/assistant', { providerId: provider.id, model: 'm', enabled: true, bounds: { concurrency: 1 } })
    assertEquals([on.json.assistant.enabled, on.json.assistant.ready, on.json.assistant.problem], [true, true, null])
    assert(await health(), 'applied live, no restart')

    // on: learning runs through the stubbed learnModel (and asks the provider for its limits once); switching on also queued the backfill
    const learn = (await call<Job>(url, token, 'POST', `/api/models/${done.modelIds[0]}/learn`)).json
    await until(async () => (['done', 'failed'].includes((await call<Job>(url, token, 'GET', `/api/jobs/${learn.id}`)).json.state) ? true : null))
    const idle = () => until(async () => ((await call<Job[]>(url, token, 'GET', '/api/jobs?state=queued,running,paused&type=learn-all')).json.length === 0 ? true : null))
    await idle()
    assert(calls.learned >= 1)
    assert(calls.provider >= 1)

    // a disabled provider makes it unusable; off again stops it all
    const disabled = await call<AiSettings>(url, token, 'PUT', `/api/ai/providers/${provider.id}`, { enabled: false })
    assertEquals(disabled.status, 200)
    assertFalse(await health())
    await call(url, token, 'PUT', `/api/ai/providers/${provider.id}`, { enabled: true })
    assert(await health())
    await call(url, token, 'PUT', '/api/ai/assistant', { enabled: false })
    assertFalse(await health())
    await idle()
    const before = { ...calls }
    assertEquals((await call(url, token, 'POST', '/api/learn')).status, 409)
    assertEquals(calls, before)

    // removing the provider the assistant uses turns it off
    await call(url, token, 'PUT', '/api/ai/assistant', { enabled: true })
    assert(await health())
    await call(url, token, 'DELETE', `/api/ai/providers/${provider.id}`)
    const after = (await call<AiSettings>(url, token, 'GET', '/api/ai')).json.assistant
    assertEquals([after.enabled, after.providerId, after.ready], [false, null, false])
  }, { assistant: { fetch: stub, learnModel: () => { calls.learned++; return Promise.resolve({ profile: profile as never }) } } })
})

test('the old WEIGHTROOM_AI_* variables are ignored: the assistant stays off', async () => {
  const home = await mkdtemp(join(tmpdir(), 'weightroom-ai-env-'))
  const logged: string[] = []
  const original = console.error
  console.error = (...args: unknown[]) => void logged.push(args.join(' '))
  try {
    const server = await createServer({
      home, sources: { hf: await fakeHuggingFace() },
      env: { WEIGHTROOM_AI_BASE_URL: 'http://old.invalid/v1', WEIGHTROOM_AI_MODEL: 'old', WEIGHTROOM_AI_API_KEY: KEY },
    })
    try {
      const health = await (await server.app.fetch(new Request('http://127.0.0.1/api/health'))).json() as Health
      assertFalse(health.assistant)
    } finally {
      server.close()
    }
  } finally {
    console.error = original
    await rm(home, { recursive: true, force: true })
  }
  const line = logged.find((message) => message.includes('WEIGHTROOM_AI_BASE_URL'))
  assert(line?.includes('ignored'), logged.join('\n'))
  assertFalse(logged.join('\n').includes(KEY))
})

test('account sign-in (xAI device code): the code and link reach the UI, the token stays on the server and signs the provider in', async () => {
  const TOKEN = 'access-token-xai-0123456789'
  let polls = 0
  const aiFetch: typeof fetch = (input, init) => {
    const request = new Request(input, init)
    if (request.url === 'https://auth.x.ai/oauth2/device/code') {
      return Promise.resolve(Response.json({ device_code: 'dev', user_code: 'ABCD-1234', verification_uri: 'https://x.ai/device', interval: 1, expires_in: 60 }))
    }
    if (request.url === 'https://auth.x.ai/oauth2/token') {
      return Promise.resolve(++polls < 2 ? Response.json({ error: 'authorization_pending' }, { status: 400 }) : Response.json({ access_token: TOKEN, refresh_token: 'refresh-0123456789', expires_in: 3600 }))
    }
    return Promise.resolve(new Response('no', { status: 404 }))
  }
  await withServer(async ({ url, token, home }) => {
    const provider = (await call<AiSettings>(url, token, 'GET', '/api/ai')).json.providers.find((item) => item.kind === 'xai')!
    assertEquals([provider.account?.signedIn, provider.configured], [false, false])
    await call(url, token, 'POST', `/api/ai/providers/${provider.id}/signin`)
    const waiting = await until(async () => {
      const current = (await call<AiSettings>(url, token, 'GET', '/api/ai')).json.providers.find((item) => item.kind === 'xai')!
      return current.account?.login?.phase === 'waiting' ? current : null
    })
    assertEquals([waiting.account?.login?.userCode, waiting.account?.login?.verificationUri], ['ABCD-1234', 'https://x.ai/device'])
    const signedIn = await until(async () => {
      const response = await call<AiSettings>(url, token, 'GET', '/api/ai')
      assertFalse(response.text.includes(TOKEN))
      return response.json.providers.find((item) => item.kind === 'xai')!.account?.signedIn ? response.json.providers.find((item) => item.kind === 'xai')! : null
    }, 15000)
    assertEquals([signedIn.account?.login?.phase, signedIn.configured, signedIn.using], ['done', true, 'account'])
    assert((await readFile(join(home, 'state', 'ai-secrets.json'), 'utf8')).includes(TOKEN))

    // signing out erases it
    const out = await call<AiProvider>(url, token, 'DELETE', `/api/ai/providers/${provider.id}/signin`)
    assertEquals(out.json.account?.signedIn, false)
    assertFalse((await readFile(join(home, 'state', 'ai-secrets.json'), 'utf8')).includes(TOKEN))
  }, { aiFetch })
})

test('a ChatGPT account serves the assistant through the Codex Responses API: catalog models, account headers, tool calls mapped', async () => {
  const claims = btoa(JSON.stringify({ 'https://api.openai.com/auth': { chatgpt_account_id: 'acct-1' }, email: 'me@example.com' })).replace(/=+$/, '')
  const ACCESS = `h.${claims}.sig-0123456789`
  const sse = (events: unknown[]) => events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('')
  const { createAssistantClient } = await import('../../assistant/mod.ts')
  const seen: { url: string; headers: Headers; body: Record<string, unknown> }[] = []
  const codexFetch: typeof fetch = async (input, init) => {
    const request = new Request(input, init)
    seen.push({ url: request.url, headers: request.headers, body: await request.json() })
    return new Response(sse([
      { type: 'response.output_item.done', item: { type: 'message', content: [{ type: 'output_text', text: 'Looking.' }] } },
      { type: 'response.output_item.done', item: { type: 'function_call', call_id: 'c1', name: 'fetch_page', arguments: '{"url":"x"}' } },
      { type: 'response.completed', response: { output: [] } },
    ]), { headers: { 'content-type': 'text/event-stream' } })
  }
  const client = createAssistantClient({ baseUrl: 'https://chatgpt.com/backend-api', model: 'gpt-5.5', apiKey: ACCESS, wire: 'codex' }, codexFetch)
  const completion = await client.chat(
    [{ role: 'system', content: 'sys' }, { role: 'user', content: 'hi' }, { role: 'assistant', content: null, tool_calls: [{ id: 'c0', type: 'function', function: { name: 'fetch_page', arguments: '{}' } }] }, { role: 'tool', tool_call_id: 'c0', content: 'page' }],
    [{ type: 'function', function: { name: 'fetch_page', description: 'd', parameters: { type: 'object' } } }],
  )
  assertEquals(seen[0].url, 'https://chatgpt.com/backend-api/codex/responses')
  assertEquals([seen[0].headers.get('chatgpt-account-id'), seen[0].headers.get('authorization')], ['acct-1', `Bearer ${ACCESS}`])
  assertEquals(seen[0].body.instructions, 'sys')
  assertEquals((seen[0].body.input as { type?: string }[]).map((item) => item.type ?? 'user'), ['user', 'function_call', 'function_call_output'])
  assertEquals(completion.choices[0].message.content, 'Looking.')
  assertEquals(completion.choices[0].message.tool_calls, [{ id: 'c1', type: 'function', function: { name: 'fetch_page', arguments: '{"url":"x"}' } }])
  assertEquals(completion.choices[0].finish_reason, 'tool_calls')

  // the server side: with only a ChatGPT sign-in held, the assistant is usable and the model list is the Codex catalog
  const home = await mkdtemp(join(tmpdir(), 'weightroom-ai-codex-'))
  try {
    const { openAi, CODEX_MODELS } = await import('../src/ai.ts')
    await mkdir(join(home, 'state'), { recursive: true })
    await writeFile(join(home, 'state', 'ai-secrets.json'), JSON.stringify({ openai: { oauth: { access: ACCESS, refresh: 'r-0123456789', expires: Date.now() + 3_600_000, accountId: 'acct-1' } } }), 'utf8')
    const ai = await openAi(join(home, 'state'), { changed: () => {} })
    const openai = ai.settings().providers.find((item) => item.id === 'openai')!
    assertEquals([openai.configured, openai.using], [true, 'account'])
    assertEquals((await ai.models('openai')).models, CODEX_MODELS)
    await ai.updateAssistant({ providerId: 'openai', model: 'gpt-5.5', enabled: true })
    const config = (await ai.assistantConfig())!.config
    assertEquals([config.wire, config.baseUrl, config.accountId], ['codex', 'https://chatgpt.com/backend-api', 'acct-1'])
    // a key as well: the account stays first until the preference changes
    await ai.updateProvider('openai', { apiKey: 'sk-0123456789abcdef' })
    assertEquals(ai.settings().providers.find((item) => item.id === 'openai')!.using, 'account')
    await ai.updateProvider('openai', { auth: 'key' })
    assertEquals((await ai.assistantConfig())!.config.wire, undefined)
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})

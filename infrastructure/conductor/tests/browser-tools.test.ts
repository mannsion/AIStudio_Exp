import { test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { runtimeConfig } from './test-helpers.ts'
import type * as Service from '../../browser/server/types.ts'
import type { FindResult, PageView, SearchResult } from '../server/agents/toolsets/browser-client.ts'
import { createServer } from '../server/main.ts'
import type { AgentRunResult, ProxyConfig, QueueSnapshot } from '../server/types.ts'
import { assert, serve, waitFor } from './test-helpers.ts'

/**
 * The browser toolset end to end inside the proxy: a research run whose fake
 * model calls web_search and open_page, a fake browser service answering in the
 * service's contract, the run's browser session closed afterwards; the toolset
 * off; the service down; and several runs browsing at once.
 */

// The client's response types are the parts of the browser service's contract it reads: they must stay compatible.
const _page = (value: Service.PageView): PageView => value
const _search = (value: Service.SearchResult): SearchResult => value
const _find = (value: Service.FindResult): FindResult => value

type ChatBody = { messages: { role: string; content: unknown }[]; tools?: { function: { name: string } }[] }

function sse(events: unknown[]) {
  return new Response(`${events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('')}data: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
}
const chunk = (id: string) => ({ id, object: 'chat.completion.chunk', created: 0, model: 'test-model' })
function toolCall(name: string, args: unknown) {
  const id = crypto.randomUUID()
  return sse([
    { ...chunk(id), choices: [{ index: 0, delta: { role: 'assistant', tool_calls: [{ index: 0, id, type: 'function', function: { name, arguments: JSON.stringify(args) } }] }, finish_reason: null }] },
    { ...chunk(id), choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
  ])
}
const reply = (text: string) => sse([{ ...chunk(crypto.randomUUID()), choices: [{ index: 0, delta: { role: 'assistant', content: text }, finish_reason: 'stop' }] }])

const page = (url: string, content: string): Service.PageView => ({ url, title: 'Bun.serve', status: 200, content, offset: 0, total: content.length, nextOffset: null })

/** A fake browser service: records each call with its session, answers like the real one. */
function fakeBrowser(token: string, delayMs = 0) {
  const calls: { session: string; action: string; body: unknown }[] = []
  let open = 0
  let peak = 0
  const server = serve(async (request) => {
    if (request.headers.get('authorization') !== `Bearer ${token}`) return Response.json({ error: { code: 'unauthorized', message: 'no' } }, { status: 401 })
    const [, , id, action] = new URL(request.url).pathname.split('/')
    const session = decodeURIComponent(id)
    if (request.method === 'DELETE') {
      calls.push({ session, action: 'close', body: null })
      return Response.json({ closed: true })
    }
    const body = await request.json()
    calls.push({ session, action, body })
    open++
    peak = Math.max(peak, open)
    try {
      if (delayMs) await new Promise((done) => setTimeout(done, delayMs))
      if (action === 'search') {
        const result: Service.SearchResult = { query: body.query, results: [{ title: 'Bun.serve - Bun docs', url: 'https://bun.sh/docs/api/http#bun-serve', snippet: 'Serves HTTP requests.' }] }
        return Response.json(result)
      }
      if (action === 'open') return Response.json(page(body.url, '# Bun.serve\n\nServes HTTP requests with the given handler. [Examples][1]'))
      return Response.json({ error: { code: 'no_page', message: 'Nothing is open.' } }, { status: 409 })
    } finally {
      open--
    }
  })
  return { ...server, calls, peak: () => peak }
}

/** Model: search, open the first result, then answer with what the page said. */
function researcher(body: ChatBody): Response {
  const results = body.messages.filter((message) => message.role === 'tool').map((message) => String(message.content))
  if (results.length === 0) return toolCall('web_search', { query: 'Bun.serve documentation' })
  if (results.length === 1) return toolCall('open_page', { url: 'https://bun.sh/docs/api/http#bun-serve' })
  return reply(`Bun.serve serves HTTP requests. ${results[1].includes('Serves HTTP requests') ? 'Source: https://bun.sh/docs/api/http#bun-serve' : 'No source.'}`)
}

async function withProxy(options: { toolsets: string[]; browser: { url: string; token: string } | null; model: (body: ChatBody) => Response }, run: (ctx: {
  ask: (sessionId: string, message: string) => Promise<{ status: number; body: AgentRunResult & { error?: { message: string } } }>
  queue: () => Promise<QueueSnapshot>
  bodies: ChatBody[]
}) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-ai-proxy-browser-'))
  const bodies: ChatBody[] = []
  const model = serve(async (request) => {
    const body = await request.json() as ChatBody
    bodies.push(body)
    return options.model(body)
  })
  let self = ''
  const server = await createServer(dir, () => self)
  const http = serve(server.handler)
  self = http.url
  const call = (path: string, init: RequestInit = {}) => fetch(`${http.url}${path}`, { ...init, headers: { authorization: `Bearer ${server.token}`, 'content-type': 'application/json' } })
  const config: ProxyConfig = {
    ...runtimeConfig(),
    revision: 'browser', agents: { research: { model: { provider: 'venice', model: 'test-model' }, toolsets: options.toolsets } },
    browser: options.browser ? { baseUrl: options.browser.url, token: options.browser.token } : null,
    providers: [{ id: 'venice', label: 'Venice', baseUrl: `${model.url}/v1`, apiKey: 'k', api: 'openai-completions', parallel: true, maxParallel: 4, enabled: true }],
  }
  try {
    assert((await call('/config', { method: 'PUT', body: JSON.stringify(config) })).ok)
    await run({
      bodies,
      queue: async () => await (await call('/queue')).json() as QueueSnapshot,
      ask: async (sessionId, message) => {
        const response = await call('/agents/research/runs', { method: 'POST', body: JSON.stringify({ sessionId, message }) })
        return { status: response.status, body: await response.json() }
      },
    })
  } finally {
    await server.agents.stop()
    await http.close()
    await model.close()
    await rm(dir, { recursive: true, force: true })
  }
}

test('the research agent searches and reads pages in its own browser session, closed when the run ends', async () => {
  const browser = fakeBrowser('browser-token')
  try {
    await withProxy({ toolsets: ['browser'], browser: { url: browser.url, token: 'browser-token' }, model: researcher }, async ({ ask, queue, bodies }) => {
      const { status, body } = await ask('image-scratchpad:s1', 'How does Bun.serve work?')
      assert(status === 200 && body.text.includes('Source: https://bun.sh/docs'), JSON.stringify(body))
      assert(bodies[0].tools?.some((tool) => tool.function.name === 'web_search') && bodies[0].tools.some((tool) => tool.function.name === 'open_page'), 'the model is offered the browser tools')
      assert(String(bodies[0].messages[0].content).includes('Web browser:'), 'the browser rules join the instructions')
      assert(browser.calls.map((item) => item.action).join() === 'search,open,close', browser.calls.map((item) => item.action).join())
      assert(browser.calls.every((item) => item.session === body.runId), 'every action uses the run\'s own session')
      const run = (await queue()).runs.find((item) => item.id === body.runId)
      assert(run?.state === 'done' && run.activity === null, JSON.stringify(run))
    })
  } finally {
    await browser.close()
  }
})

test('without the browser toolset (or without a browser service) the model gets no browser tools', async () => {
  for (const options of [{ toolsets: [], browser: { url: 'http://127.0.0.1:9', token: 't' } }, { toolsets: ['browser'], browser: null }]) {
    await withProxy({ ...options, model: () => reply('From memory.') }, async ({ ask, bodies }) => {
      const { status } = await ask('s', 'Anything')
      assert(status === 200)
      assert(!(bodies[0].tools ?? []).some((tool) => tool.function.name === 'web_search'), JSON.stringify(bodies[0].tools))
      assert(!String(bodies[0].messages[0].content).includes('Web browser:'))
    })
  }
})

test('a browser service that is down becomes a tool error the model can work around', async () => {
  const dead = serve(() => new Response(null))
  const url = dead.url
  await dead.close()
  await withProxy({
    toolsets: ['browser'], browser: { url, token: 't' },
    model: (body) => body.messages.some((message) => message.role === 'tool') ? reply(`Could not browse: ${String(body.messages.at(-1)!.content)}`) : toolCall('web_search', { query: 'x' }),
  }, async ({ ask }) => {
    const { status, body } = await ask('s', 'Look it up')
    assert(status === 200 && body.text.includes("browser service isn't running"), body.text)
  })
})

test('several runs browse at the same time, each in its own session', async () => {
  const browser = fakeBrowser('browser-token', 150)
  try {
    await withProxy({ toolsets: ['browser'], browser: { url: browser.url, token: 'browser-token' }, model: researcher }, async ({ ask }) => {
      const results = await Promise.all(['a', 'b', 'c'].map((name) => ask(`image-scratchpad:${name}`, 'How does Bun.serve work?')))
      assert(results.every((result) => result.status === 200), JSON.stringify(results.map((result) => result.status)))
      const sessions = new Set(browser.calls.map((item) => item.session))
      assert(sessions.size === 3, `${sessions.size} sessions`)
      assert(browser.peak() >= 2, `the browser saw ${browser.peak()} actions at once`)
      await waitFor(() => browser.calls.filter((item) => item.action === 'close').length === 3, 2000)
    })
  } finally {
    await browser.close()
  }
})

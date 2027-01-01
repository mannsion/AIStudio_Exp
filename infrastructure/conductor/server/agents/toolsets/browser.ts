import { defineTool, useTool } from '@flue/runtime'
import * as v from 'valibot'
import { once, type ProxyToolset, type RunContext, type ToolResult } from '../runs.ts'
import { BrowserServiceError, createBrowserClient, type BrowserClient, type PageView } from './browser-client.ts'

/**
 * Browser: search the web and read pages as text through the browser service
 * (infrastructure/browser). Each run gets its own isolated browser session (its
 * id is the run id), closed when the run ends; many runs browse at once. Plain
 * function tools, so any provider's model with tool calling can use them.
 */
function describe(url: string, limit: number): string {
  try {
    const parsed = new URL(url)
    const text = `${parsed.host}${parsed.pathname === '/' ? '' : parsed.pathname}`
    return text.length > limit ? `${text.slice(0, limit - 1)}…` : text
  } catch {
    return url.slice(0, limit)
  }
}

/** A page slice as the model reads it. */
function pageOutput(page: PageView) {
  const end = page.offset + page.content.length
  return {
    url: page.url,
    title: page.title,
    ...(page.status !== null && page.status >= 400 ? { status: page.status } : {}),
    text: page.content,
    position: `characters ${page.offset}–${end} of ${page.total}`,
    more: page.nextOffset === null ? null : `read_page with offset ${page.nextOffset} continues (${page.total - page.nextOffset} characters left)`,
  }
}

/** Per run: the client, and whether its browser session exists (closed when the run ends). */
const sessions = new WeakMap<RunContext, { client: BrowserClient; opened: boolean }>()

function session(context: RunContext) {
  let state = sessions.get(context)
  if (!state) {
    state = { client: createBrowserClient(context.browser!, context.policy.browserTools), opened: false }
    sessions.set(context, state)
  }
  if (!state.opened) {
    state.opened = true
    const client = state.client
    context.onFinish(async () => { await client.close(context.runId).catch(() => {}) })
  }
  return state.client
}

/** Run one browser action as a tool call: activity in the queue, errors as a result the model can act on. */
function action(context: RunContext, toolCallId: string, activity: string, work: (client: BrowserClient) => Promise<ToolResult['output']>): Promise<ToolResult> {
  return once(context, toolCallId, async () => {
    context.setActivity(activity)
    try {
      return { output: await work(session(context)) }
    } catch (error) {
      context.signal.throwIfAborted()
      const message = error instanceof BrowserServiceError || error instanceof Error ? error.message : String(error)
      return { output: { ok: false, error: message } }
    } finally {
      context.setActivity(null)
    }
  })
}

const ref = v.pipe(v.number(), v.integer(), v.minValue(1))

function register(context: RunContext) {
  const id = context.runId
  const signal = context.signal
  const policy = context.policy.browserTools
  const enabled = context.toolAvailability.browser?.tools ?? {}

  if (enabled.web_search) useTool(defineTool({
    name: 'web_search',
    description: policy.descriptions.web_search,
    input: v.strictObject({ query: v.pipe(v.string(), v.minLength(1), v.maxLength(policy.queryChars)) }),
    run: ({ data, toolCallId }) => action(context, toolCallId, `Searching: ${data.query.slice(0, policy.activityChars)}`, async (client) => {
      const found = await client.search(id, data.query, signal)
      return { query: found.query, results: found.results }
    }),
  }))

  if (enabled.open_page) useTool(defineTool({
    name: 'open_page',
    description: policy.descriptions.open_page,
    input: v.strictObject({ url: v.pipe(v.string(), v.minLength(1), v.maxLength(policy.urlChars)) }),
    run: ({ data, toolCallId }) => action(context, toolCallId, `Reading ${describe(data.url, policy.activityChars)}`, async (client) => pageOutput(await client.open(id, data.url, signal))),
  }))

  if (enabled.read_page) useTool(defineTool({
    name: 'read_page',
    description: policy.descriptions.read_page,
    input: v.strictObject({
      offset: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
      length: v.optional(v.pipe(v.number(), v.integer(), v.minValue(policy.readMinChars), v.maxValue(policy.readMaxChars))),
    }),
    run: ({ data, toolCallId }) => action(context, toolCallId, 'Reading the page', async (client) => pageOutput(await client.read(id, data.offset, data.length, signal))),
  }))

  if (enabled.find_in_page) useTool(defineTool({
    name: 'find_in_page',
    description: policy.descriptions.find_in_page,
    input: v.strictObject({ text: v.pipe(v.string(), v.minLength(1), v.maxLength(policy.findChars)) }),
    run: ({ data, toolCallId }) => action(context, toolCallId, `Finding "${data.text.slice(0, policy.findPreviewChars)}"`, async (client) => {
      const found = await client.find(id, data.text, signal)
      return { url: found.url, total: found.total, matches: found.matches }
    }),
  }))

  if (enabled.click) useTool(defineTool({
    name: 'click',
    description: policy.descriptions.click,
    input: v.strictObject({ ref }),
    run: ({ data, toolCallId }) => action(context, toolCallId, 'Following a link', async (client) => pageOutput(await client.click(id, data.ref, signal))),
  }))

  if (enabled.type_text) useTool(defineTool({
    name: 'type_text',
    description: policy.descriptions.type_text,
    input: v.strictObject({ ref, text: v.pipe(v.string(), v.maxLength(policy.typeChars)), submit: v.optional(v.boolean()) }),
    run: ({ data, toolCallId }) => action(context, toolCallId, 'Filling in a form', async (client) => pageOutput(await client.type(id, data.ref, data.text, data.submit ?? false, signal))),
  }))

  if (enabled.go_back) useTool(defineTool({
    name: 'go_back',
    description: policy.descriptions.go_back,
    input: v.strictObject({}),
    run: ({ toolCallId }) => action(context, toolCallId, 'Going back', async (client) => pageOutput(await client.back(id, signal))),
  }))
}

export const browser: ProxyToolset = {
  id: 'browser',
  available: (context) => context.browser !== null,
  instructions: (context) => context.policy.browserTools.instructions,
  register,
}

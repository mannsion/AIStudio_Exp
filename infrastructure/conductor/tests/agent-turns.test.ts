import { test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PLUGIN_CONTRACT_VERSION } from '../contracts/plugins.ts'
import { createServer } from '../server/main.ts'
import { createTurnHost, type TurnHostOptions } from '../server/agents/turns.ts'
import { resolveProviderPlugin } from '../server/providers/index.ts'
import { collapseOldResults, ContextFullError, dropOldExchanges, dropOldestImage, dropOldThinking, loopModel, runLoop, type LoopModel, type LoopTool } from '../server/agents/loop.ts'
import type { Message } from '@earendil-works/pi-ai'
import { parseAgentTurnPlan, type AgentStateRefresh, type AgentTurnOutcome, type AgentTurnPlan, type ToolProviderRequest } from '../contracts/agents.ts'
import type { JobRecord } from '../contracts/jobs.ts'
import type { EventPublisher } from '../server/events/publisher.ts'
import type { ProxyConfig } from '../server/types.ts'
import { assert, assertEquals, deferred, runtimeConfig, serve, waitFor } from './test-helpers.ts'

/**
 * AIStudio agent turns inside Conductor: a fake OpenAI-compatible model behind Conductor's own provider
 * routes, and a fake app tool provider that checks the capability token and records every RPC.
 */
type Chunk = Record<string, unknown>
const sse = (chunks: Chunk[]) => new Response(`${chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join('')}data: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
const base = (id: string) => ({ id, object: 'chat.completion.chunk', created: 0, model: 'test-model' })
const textReply = (...pieces: string[]) => sse([
  ...pieces.map((piece, index) => ({ ...base('r'), choices: [{ index: 0, delta: index === 0 ? { role: 'assistant', content: piece } : { content: piece }, finish_reason: null }] })),
  { ...base('r'), choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] },
])
const thinkingReply = (thinking: string) => sse([
  { ...base('k'), choices: [{ index: 0, delta: { role: 'assistant', reasoning_content: thinking }, finish_reason: null }] },
  { ...base('k'), choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] },
])
const toolReply = (name: string, args: unknown) => sse([
  { ...base('t'), choices: [{ index: 0, delta: { role: 'assistant', tool_calls: [{ index: 0, id: `call-${name}`, type: 'function', function: { name, arguments: JSON.stringify(args) } }] }, finish_reason: null }] },
  { ...base('t'), choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
])

function plan(overrides: Partial<AgentTurnPlan> = {}): AgentTurnPlan {
  return {
    model: { provider: 'custom-local', model: 'test-model', contextWindow: 32000, maxOutput: null, reasoning: false, images: false },
    prompt: 'Make the armour gothic.', images: [],
    templates: { instructions: '{{agent}}\n\n{{tools}}\n\n{{conversation}}', conversation: '{{#summary}}Summary: {{summary}}\n{{/summary}}Recent:\n{{recent}}', request: '', compaction: 'Summarize {{agent}}: {{keep}}.', compactionRequest: 'Previous: {{summary}}\nNew:\n{{messages}}', steer: '' },
    agent: 'You design heroes.', state: '', tools: 'Use set_section.', summaries: { agent: 'a hero designer', keep: 'decisions' },
    conversation: { summary: '', messages: [{ id: 'm0', line: 'user: hello' }] },
    limits: { charactersPerToken: 4, conversationBudget: 10000, recentMessages: 2, responseChars: 4000, reasoningBufferChars: 2000, activityEntries: 50, errorChars: 500, turnIdleMs: 0, imageTokens: 1024, traceEntries: 300, traceChars: 2000, window: { fullResults: 6, briefChars: 240, nudges: 3 } },
    remoteTools: [{ name: 'set_section', description: 'Set a prompt section.', parameters: { type: 'object', properties: { value: { type: 'string' } }, required: ['value'] } }],
    conductorToolsets: [],
    ...overrides,
  }
}

/**
 * A Conductor with a scripted model and a fake app (the tool provider). Like the real app, the fake answers the State
 * refresh before each request after the first: `state` (default: an empty State and no unfinished task).
 */
async function world(
  script: (body: { messages: { role: string; content: unknown }[] }, request: Request) => Response | Promise<Response>,
  provider: (request: ToolProviderRequest, token: string | null) => unknown | Promise<unknown>,
  state: (request: Extract<ToolProviderRequest, { op: 'state' }>) => AgentStateRefresh = () => ({ state: '', pending: null }),
  modelProvider?: (url: string) => ProxyConfig['providers'][number],
  hostOptions: Partial<TurnHostOptions> = {},
) {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-conductor-turns-'))
  const model = serve(async (request) => script(await request.json(), request))
  let self = ''
  const server = await createServer(dir, () => self)
  await server.queue.plugins.host.register({
    contractVersion: PLUGIN_CONTRACT_VERSION, id: 'capped-local', version: '1.0.0', kind: 'provider',
    capabilities: { dialect: 'openai-completions', auth: 'bearer', signIn: false, local: false, thinkingCapField: 'reasoning_budget_tokens' },
  })
  const http = serve(server.handler)
  self = http.url
  const calls: ToolProviderRequest[] = []
  const app = serve(async (request) => {
    const body = await request.json() as ToolProviderRequest
    calls.push(body)
    try {
      if (body.op === 'state') return Response.json(state(body))
      return Response.json(await provider(body, request.headers.get('authorization')?.replace(/^Bearer /, '') ?? null) ?? { ok: true })
    } catch (error) {
      return Response.json({ error: { message: error instanceof Error ? error.message : String(error) } }, { status: Number((error as { status?: number }).status ?? 500) })
    }
  })
  const config: ProxyConfig = {
    ...runtimeConfig(), revision: 'turns', agents: {}, browser: null,
    providers: [modelProvider?.(model.url) ?? { id: 'custom-local', label: 'Local', baseUrl: `${model.url}/v1`, apiKey: null, api: 'openai-completions', parallel: false, maxParallel: 1, enabled: true }],
  }
  server.config.set(config)
  const events: { scope: string; topic: string; payload: Record<string, unknown> }[] = []
  const cancelled: string[] = []
  const childJobs: JobRecord[] = []
  const turns = createTurnHost({
    selfUrl: () => self, token: server.token, cancelRequest: (key) => { server.queue.cancelKey(key) }, config: () => server.config.get(), agentPlugins: () => server.queue.plugins.host.agents(),
    thinkingCapField: (provider) => resolveProviderPlugin(provider, server.queue.plugins.host).capabilities.thinkingCapField ?? null,
    publisher: () => ({ publish: (scope: string, topic: string, payload: unknown) => { events.push({ scope, topic, payload: payload as Record<string, unknown> }) }, publishOnChange() {}, forget() {}, forgetScope() {} }) as unknown as EventPublisher,
    jobs: { view: () => ({ at: 0, lanes: [], workers: [], cards: [], own: childJobs, othersAhead: 0, usage: { requests: 0, failed: 0, throttled: 0, inputTokens: 0, outputTokens: 0, costUsd: 0 } }), cancel: (id: string) => { cancelled.push(id); return undefined } },
    ...hostOptions,
  })
  const submit = (turnId: string, extra: { workspaceId?: string; sessionId?: string; token?: string } = {}) => turns.submit({
    turnId, workspaceId: extra.workspaceId ?? 'ws-1', sessionId: extra.sessionId ?? 'hero-designer:h1', profileId: 'hero-designer', subjectId: 'h1',
    messageId: `msg-${turnId}`, text: `request ${turnId}`, provider: { token: extra.token ?? `cap-${turnId}`, url: app.url },
  })
  const finished = (turnId: string) => calls.find((call): call is Extract<ToolProviderRequest, { op: 'finish' }> => call.op === 'finish' && call.turnId === turnId)?.outcome
  return {
    turns, queue: server.queue, submit, calls, events, cancelled, childJobs, finished,
    async close() {
      turns.stop()
      await server.agents.stop()
      await http.close(); await model.close(); await app.close()
      await rm(dir, { recursive: true, force: true })
    },
  }
}

test('a turn prepares, calls an app tool with its capability token, streams and reports its outcome', async () => {
  const requests: string[] = []
  const tokens: (string | null)[] = []
  let step = 0
  const w = await world((body) => {
    requests.push(String(body.messages[0]?.content ?? ''))
    return step++ === 0 ? toolReply('set_section', { value: 'fluted plate' }) : textReply('Done: ', 'gothic plate.')
  }, (request, token) => {
    tokens.push(token)
    if (request.op === 'prepare') return plan()
    if (request.op === 'tool') return { output: { ok: true }, activity: [{ id: 'a1', kind: 'prompt', label: 'Set the armour', status: 'done', detail: null, imageId: null, at: 1 }] }
    return { ok: true }
  })
  try {
    const view = w.submit('t1')
    assert(view.turn?.running && view.turn.id === 't1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    const outcome = w.finished('t1') as AgentTurnOutcome
    assertEquals(outcome.phase, 'complete')
    assert(outcome.ran && outcome.response === 'Done: gothic plate.' && outcome.activity[0]?.label === 'Set the armour', JSON.stringify(outcome))
    assert(tokens.every((token) => token === 'cap-t1'), 'every RPC carries the turn\'s capability token')
    assertEquals(w.calls.map((call) => call.op), ['prepare', 'tool', 'state', 'finish'])
    assert(requests[0].includes('You design heroes.') && requests[0].includes('user: hello'), 'instructions are assembled from the plan')
    const turnEvents = w.events.filter((event) => event.topic === 'agent.turn')
    assert(turnEvents.length > 0 && turnEvents.every((event) => event.scope === 'workspace:ws-1'))
    // the turn's last event follows the report of its outcome by a moment
    const lastPhase = () => (w.events.filter((event) => event.topic === 'agent.turn').at(-1)!.payload.turn as { phase: string }).phase
    await waitFor(() => lastPhase() === 'complete', 2000)
  } finally { await w.close() }
})

test('a turn on Google\'s Gemini API calls an app tool and replays the call with its thought signature', async () => {
  const requests: { path: string; key: string | null; body: Record<string, unknown> }[] = []
  const gemini = (frame: unknown) => new Response(`data: ${JSON.stringify(frame)}\r\n\r\n`, { headers: { 'content-type': 'text/event-stream' } })
  const w = await world((body, request) => {
    const url = new URL(request.url)
    requests.push({ path: url.pathname + url.search, key: request.headers.get('x-goog-api-key'), body: body as unknown as Record<string, unknown> })
    return requests.length === 1
      ? gemini({ candidates: [{ content: { role: 'model', parts: [{ functionCall: { id: 'call-1', name: 'set_section', args: { value: 'fluted plate' } }, thoughtSignature: 'c2lnbmF0dXJl' }] }, finishReason: 'STOP' }], usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5 } })
      : gemini({ candidates: [{ content: { role: 'model', parts: [{ text: 'Done: gothic plate.' }] }, finishReason: 'STOP' }], usageMetadata: { promptTokenCount: 20, candidatesTokenCount: 4 } })
  }, (request) => {
    if (request.op === 'prepare') return plan({ model: { provider: 'google', model: 'gemini-3.8-flash', contextWindow: 1048576, maxOutput: null, reasoning: false, images: false } })
    if (request.op === 'tool') return { output: { ok: true }, activity: [] }
    return { ok: true }
  }, undefined, (url) => ({ id: 'google', label: 'Google Gemini', baseUrl: `${url}/v1beta`, apiKey: 'gemini-key', api: 'google-generative-ai', parallel: true, maxParallel: 4, enabled: true }))
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    const outcome = w.finished('t1') as AgentTurnOutcome
    assert(outcome.phase === 'complete' && outcome.response === 'Done: gothic plate.', JSON.stringify(outcome))
    const route = '/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse'
    assertEquals(requests.map((item) => [item.path, item.key]), [[route, 'gemini-key'], [route, 'gemini-key']])
    assert(!('maxOutputTokens' in ((requests[0].body.generationConfig ?? {}) as object)), 'no unknown answer limit is sent')
    // Gemini 3 refuses a replayed call without its signature: the second request carries it, then the tool's result
    const parts = (requests[1].body.contents as { parts: Record<string, unknown>[] }[]).flatMap((content) => content.parts)
    assert(parts.some((part) => part.functionCall && part.thoughtSignature === 'c2lnbmF0dXJl'), JSON.stringify(parts))
    assert(parts.some((part) => (part.functionResponse as { name?: string } | undefined)?.name === 'set_section'), JSON.stringify(parts))
  } finally { await w.close() }
})

test('a running turn is steered before its next model request, and its log shows each step, tool call and message', async () => {
  const bodies: string[] = []
  let step = 0
  const release = deferred<void>()
  const toolStarted = deferred<void>()
  const w = await world((body) => {
    bodies.push(JSON.stringify(body.messages))
    return step++ === 0 ? toolReply('set_section', { value: 'fluted plate' }) : textReply('Gold trim added.')
  }, async (request) => {
    if (request.op === 'prepare') return plan({ templates: { ...plan().templates, steer: 'The user adds: {{text}}' } })
    if (request.op === 'tool') { toolStarted.resolve(); await release.promise; return { output: { ok: true, section: 'armour' }, activity: [] } }
    return { ok: true }
  })
  try {
    w.submit('t1')
    await toolStarted.promise
    assert(w.turns.steer('ws-1', 't1', 'add gold trim'))
    const pending = w.turns.session('ws-1', 'hero-designer:h1')!.turn!.trace
    assert(pending.some((entry) => entry.kind === 'steer' && !entry.delivered), JSON.stringify(pending))
    release.resolve()
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    const outcome = w.finished('t1') as AgentTurnOutcome
    assertEquals(outcome.phase, 'complete')
    assert(!bodies[0].includes('add gold trim') && bodies[1].includes('The user adds: add gold trim'), bodies[1])
    assertEquals(outcome.trace.map((entry) => entry.kind), ['model', 'tool', 'steer', 'model'])
    const tool = outcome.trace[1]
    assert(tool.kind === 'tool' && tool.name === 'set_section' && tool.input.includes('fluted plate') && tool.output?.includes('armour') && tool.finishedAt !== null, JSON.stringify(tool))
    assert(outcome.trace[2].kind === 'steer' && outcome.trace[2].delivered)
    assert(outcome.trace[3].kind === 'model' && outcome.trace[3].text === 'Gold trim added.')
    let refused = false
    try { w.turns.steer('ws-1', 't1', 'too late') } catch { refused = true }
    assert(refused, 'a finished turn takes no steering')
  } finally { await w.close() }
})

test('a live view sends older tool calls light but still as JSON, so a label after a long prompt survives', async () => {
  let step = 0
  const long = `a weathered lighthouse keeper ${'in a storm '.repeat(80)}`
  const w = await world(() => step++ < 30 ? toolReply('set_section', { value: long, label: `keeper ${step}` }) : textReply('Done.'), (request) => {
    if (request.op === 'prepare') return plan({ remoteTools: [{ name: 'set_section', description: 'Set a prompt section.', parameters: { type: 'object', properties: { value: { type: 'string' }, label: { type: 'string' } }, required: ['value'] } }] })
    if (request.op === 'tool') return { output: { ok: true, echo: long }, activity: [] }
    return { ok: true }
  })
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 10000)
    const seen = () => w.events.filter((event) => event.topic === 'agent.turn').map((event) => event.payload.turn as { running: boolean; trace: { kind: string; input?: string; output?: string | null }[] } | null)
    // the turn's last views follow the report of its outcome by a moment
    await waitFor(() => seen().some((turn) => (turn?.trace.length ?? 0) > 48), 2000).catch(() => {})
    const views = seen()
    const late = views.findLast((turn) => (turn?.trace.length ?? 0) > 48)
    assert(late, `a view with more than the whole entries (longest: ${Math.max(...views.map((turn) => turn?.trace.length ?? 0))})`)
    const first = late.trace.find((entry) => entry.kind === 'tool')!
    const input = JSON.parse(first.input!) as { value: string; label: string }
    assert(input.label === 'keeper 1' && input.value.length < long.length && input.value.endsWith('…'), first.input)
    assert(JSON.parse(first.output!).ok === true, 'its output is JSON too')
    const outcome = w.finished('t1') as AgentTurnOutcome
    assert(outcome.trace.some((entry) => entry.kind === 'tool' && entry.input.includes(long.trim())), 'the outcome keeps every entry whole')
  } finally { await w.close() }
})

test('every request of a turn carries its reasoning level and the thinking cap in the field its plugin declares', async () => {
  const bodies: Record<string, unknown>[] = []
  let step = 0
  let ask: ((text: string) => Promise<string>) | null = null
  const w = await world((body) => {
    bodies.push(body as unknown as Record<string, unknown>)
    if (JSON.stringify(body.messages).includes('You judge images')) return textReply('{"score": 7}')
    return step++ === 0 ? toolReply('set_section', { value: 'fluted plate' }) : textReply('Judged.')
  }, async (request) => {
    if (request.op === 'prepare') return plan({ model: { ...plan().model, reasoning: true, effort: 'medium', thinkingTokens: 12000 } })
    if (request.op === 'tool') { await ask!('Judge this.'); return { output: { ok: true }, activity: [] } }
    return { ok: true }
  }, undefined, (url) => ({ id: 'custom-local', label: 'Local', baseUrl: `${url}/v1`, apiKey: null, api: 'openai-completions', plugin: 'capped-local', parallel: false, maxParallel: 1, enabled: true }))
  ask = (text) => w.turns.ask('t1', { workspaceId: 'ws-1', system: 'You judge images.', prompt: text, reasoning: 'low' })
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    assertEquals(bodies.length, 3)
    assert(bodies.every((body) => body.reasoning_budget_tokens === 12000), JSON.stringify(bodies.map((body) => body.reasoning_budget_tokens)))
    assertEquals(bodies.map((body) => body.reasoning_effort), ['medium', 'low', 'medium'])
  } finally { await w.close() }
})

test('a tool asks the running turn\'s model a one-off question with a picture, in its own context', async () => {
  const bodies: { messages: { role: string; content: unknown }[] }[] = []
  let step = 0
  let ask: ((text: string) => Promise<string>) | null = null
  let answer = ''
  const w = await world((body) => {
    bodies.push(body)
    if (JSON.stringify(body.messages).includes('You judge images')) return textReply('{"score": 7}')
    return step++ === 0 ? toolReply('set_section', { value: 'fluted plate' }) : textReply('Judged.')
  }, async (request) => {
    if (request.op === 'prepare') return plan({ model: { ...plan().model, images: true } })
    if (request.op === 'tool') { answer = await ask!('Judge this.'); return { output: { ok: true }, activity: [] } }
    return { ok: true }
  })
  ask = (text) => w.turns.ask('t1', { workspaceId: 'ws-1', system: 'You judge images.', prompt: text, images: [{ data: 'aGVsbG8=', mimeType: 'image/png' }] })
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    assertEquals(answer, '{"score": 7}')
    const asked = bodies.find((body) => JSON.stringify(body.messages).includes('You judge images'))!
    assert(JSON.stringify(asked.messages).includes('image_url') && !JSON.stringify(asked.messages).includes('Make the armour gothic'), 'the question goes alone, with its picture')
    assertEquals((w.finished('t1') as AgentTurnOutcome).phase, 'complete')
    let refused = false
    try { await w.turns.ask('t1', { workspaceId: 'ws-1', system: '', prompt: 'late' }) } catch { refused = true }
    assert(refused, 'a finished turn takes no questions')
  } finally { await w.close() }
})

test('a subagent works on a task beside the agent with its own instructions and tools, and the agent reads its report', async () => {
  const bodies: { system: string; tools: string[]; messages: string }[] = []
  let mainStep = 0
  let scoutStep = 0
  const w = await world((body) => {
    const raw = body as unknown as { messages: { role: string; content: unknown }[]; tools?: { function: { name: string } }[] }
    const system = String(raw.messages.find((message) => message.role === 'system')?.content ?? '')
    bodies.push({ system, tools: (raw.tools ?? []).map((tool) => tool.function.name), messages: JSON.stringify(raw.messages) })
    if (system.includes('You scout models')) return scoutStep++ === 0 ? toolReply('search_models', { query: 'armour lora' }) : textReply('Best: Gundam Armor LoRA (civitai 123).')
    if (mainStep === 0) { mainStep++; return toolReply('scout_models', { task: 'Find a LoRA for mecha armour.' }) }
    if (mainStep === 1) { mainStep++; return toolReply('scout_report', { wait: true }) }
    return textReply('Switching to the armour LoRA.')
  }, (request) => {
    if (request.op === 'prepare') return plan({
      remoteTools: [...plan().remoteTools, { name: 'search_models', description: 'Search.', parameters: { type: 'object', properties: { query: { type: 'string' } } }, agent: 'scout' }],
      subagents: [{ id: 'scout', label: 'Model scout', instructions: 'You scout models.', start: { name: 'scout_models', description: 'Start the scout.' }, report: { name: 'scout_report', description: 'Read its report.' } }],
    })
    if (request.op === 'tool') return { output: { hits: [{ id: '123', name: 'Gundam Armor' }] }, activity: [] }
    return { ok: true }
  })
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    const outcome = w.finished('t1') as AgentTurnOutcome
    assertEquals(outcome.phase, 'complete')
    const main = bodies.filter((body) => !body.system.includes('You scout models'))
    const scout = bodies.filter((body) => body.system.includes('You scout models'))
    assert(main[0].tools.includes('scout_models') && main[0].tools.includes('scout_report') && !main[0].tools.includes('search_models'), `the agent gets the task tools, not the scout's: ${main[0].tools}`)
    assert(scout[0].tools.join() === 'search_models' && scout[0].messages.includes('Find a LoRA for mecha armour.'), 'the scout gets its own tools and the task')
    assert(main.at(-1)!.messages.includes('Gundam Armor LoRA (civitai 123)'), 'the agent read the report')
    const task = outcome.trace.find((entry) => entry.kind === 'task')
    assert(task?.kind === 'task' && task.status === 'done' && task.agent === 'scout' && task.report?.includes('Gundam Armor'), JSON.stringify(task))
    assert(outcome.trace.some((entry) => entry.kind === 'tool' && entry.name === 'search_models' && entry.agent === 'scout' && entry.task === task.id), 'its tool calls are in the log under its name')
    assert(outcome.trace.filter((entry) => entry.kind === 'model' && !entry.agent).length === 3, 'the agent\'s own steps stay its own')
  } finally { await w.close() }
})

test('an agent that answers while its subagent still works is told once, and can wait for the report', async () => {
  const bodies: string[] = []
  const release = deferred<void>()
  let mainStep = 0
  const w = await world((body) => {
    const system = String(body.messages.find((message) => message.role === 'system')?.content ?? '')
    if (system.includes('You scout models')) return mainStep >= 2 ? textReply('Found the Armor LoRA.') : toolReply('search_models', { query: 'armor' })
    bodies.push(JSON.stringify(body.messages))
    mainStep++
    if (mainStep === 1) return toolReply('scout_models', { task: 'Find armour LoRAs.' })
    if (mainStep === 2) return textReply('All done.')
    if (mainStep === 3) { release.resolve(); return toolReply('scout_report', { wait: true }) }
    return textReply('The scout found the Armor LoRA.')
  }, async (request) => {
    if (request.op === 'prepare') return plan({
      remoteTools: [{ name: 'search_models', description: 'Search.', parameters: { type: 'object', properties: {} }, agent: 'scout' }],
      subagents: [{ id: 'scout', label: 'Model scout', instructions: 'You scout models.', start: { name: 'scout_models', description: 'Start.' }, report: { name: 'scout_report', description: 'Report.' }, waiting: 'The scout is still working on: {{task}} Wait for its report.' }],
    })
    if (request.op === 'tool') { await release.promise; return { output: { hits: 1 }, activity: [] } }
    return { ok: true }
  })
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    const outcome = w.finished('t1') as AgentTurnOutcome
    assert(bodies[2].includes('The scout is still working on: Find armour LoRAs. Wait for its report.'), 'the early answer is held back with a note')
    assertEquals(outcome.response, 'The scout found the Armor LoRA.')
    const task = outcome.trace.find((entry) => entry.kind === 'task')
    assert(task?.kind === 'task' && task.status === 'done', JSON.stringify(task))
  } finally { await w.close() }
})

test('a subagent that stops without a report is asked for one, and mangled tool arguments are repaired before the call', async () => {
  const scoutBodies: string[] = []
  const mainBodies: string[] = []
  const toolInputs: unknown[] = []
  let scoutStep = 0
  let mainStep = 0
  const w = await world((body) => {
    const system = String(body.messages.find((message) => message.role === 'system')?.content ?? '')
    if (system.includes('You scout models')) {
      scoutBodies.push(JSON.stringify(body.messages))
      scoutStep++
      // the local model's parameter markup leaked into a value
      if (scoutStep === 1) return toolReply('search_models', { limit: '12 <parameter name="query">neon' })
      if (scoutStep === 2) return textReply('')
      return textReply('Report: Neon LoRA (civitai 7).')
    }
    mainBodies.push(JSON.stringify(body.messages))
    return mainStep++ === 0 ? toolReply('scout_models', { task: 'Find a neon LoRA.', wait: 'True' }) : textReply('Using the Neon LoRA.')
  }, (request) => {
    if (request.op === 'prepare') return plan({
      remoteTools: [{ name: 'search_models', description: 'Search.', parameters: { type: 'object', properties: { query: { type: 'string' }, limit: { type: 'number' } } }, agent: 'scout' }],
      subagents: [{ id: 'scout', label: 'Model scout', instructions: 'You scout models.', start: { name: 'scout_models', description: 'Start.' }, report: { name: 'scout_report', description: 'Report.' }, unreported: 'Write your report now.' }],
    })
    if (request.op === 'tool') { toolInputs.push(request.arguments); return { output: { hits: 1 }, activity: [] } }
    return { ok: true }
  })
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    const outcome = w.finished('t1') as AgentTurnOutcome
    assertEquals(toolInputs[0], { limit: 12, query: 'neon' })
    assert(scoutBodies[2]?.includes('Write your report now.'), 'the empty answer is followed by the request for a report')
    const task = outcome.trace.find((entry) => entry.kind === 'task')
    assert(task?.kind === 'task' && task.status === 'done' && task.report?.includes('Neon LoRA'), JSON.stringify(task))
    assert(mainBodies[1].includes('Neon LoRA (civitai 7)'), 'wait "True" waited for the report')
    assertEquals(outcome.response, 'Using the Neon LoRA.')
  } finally { await w.close() }
})

test('a task that ends while the agent works hands its report over before the agent\'s next step', async () => {
  const mainBodies: string[] = []
  let mainStep = 0
  const w = await world((body) => {
    const system = String(body.messages.find((message) => message.role === 'system')?.content ?? '')
    if (system.includes('You scout models')) return textReply('Installed Pixel LoRA (trigger: pixel).')
    mainBodies.push(JSON.stringify(body.messages))
    mainStep++
    if (mainStep === 1) return toolReply('scout_models', { task: 'Find a pixel LoRA.' })
    if (mainStep === 2) return toolReply('make_image', {})
    return textReply('Switching to the Pixel LoRA.')
  }, async (request) => {
    if (request.op === 'prepare') return plan({
      remoteTools: [...plan().remoteTools, { name: 'make_image', description: 'Make.', parameters: { type: 'object', properties: {} } }],
      subagents: [{ id: 'scout', label: 'Model scout', instructions: 'You scout models.', start: { name: 'scout_models', description: 'Start.' }, report: { name: 'scout_report', description: 'Report.' }, finished: 'The scout finished: {{task}} Report: {{report}}' }],
    })
    // the image takes a moment; the scout is done meanwhile
    if (request.op === 'tool') { await new Promise((resolve) => setTimeout(resolve, 100)); return { output: { ok: true }, activity: [] } }
    return { ok: true }
  })
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    const outcome = w.finished('t1') as AgentTurnOutcome
    assert(mainBodies[2]?.includes('The scout finished: Find a pixel LoRA. Report: Installed Pixel LoRA (trigger: pixel).'), 'the report arrives without scout_report')
    assertEquals(mainBodies.filter((body) => body.includes('The scout finished')).length, 1)
    assertEquals(outcome.response, 'Switching to the Pixel LoRA.')
  } finally { await w.close() }
})

test('a tool call the model wrote in its reasoning instead of making it is made, and the turn goes on', async () => {
  const toolInputs: unknown[] = []
  const bodies: string[] = []
  let step = 0
  const w = await world((body) => {
    bodies.push(JSON.stringify(body.messages))
    step++
    if (step === 1) return thinkingReply('Let me check the gallery.\n\n<tool_call>\n<function=list_images>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>')
    return textReply('Two images so far.')
  }, (request) => {
    if (request.op === 'prepare') return plan({ remoteTools: [{ name: 'list_images', description: 'List.', parameters: { type: 'object', properties: { limit: { type: 'number' } } } }] })
    if (request.op === 'tool') { toolInputs.push(request.arguments); return { output: { images: 2 }, activity: [] } }
    return { ok: true }
  })
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    const outcome = w.finished('t1') as AgentTurnOutcome
    assertEquals(toolInputs, [{ limit: 5 }])
    assert(bodies[1]?.includes('tool_calls') && bodies[1].includes('list_images'), 'the recovered call and its result go back to the model')
    assertEquals(outcome.response, 'Two images so far.')
  } finally { await w.close() }
})

test('a task still running when the turn ends is stopped and logged as cancelled', async () => {
  const release = deferred<void>()
  let mainStep = 0
  const w = await world((body) => {
    const system = String(body.messages.find((message) => message.role === 'system')?.content ?? '')
    if (system.includes('You scout models')) return toolReply('search_models', { query: 'slow' })
    return mainStep++ === 0 ? toolReply('scout_models', { task: 'Look around.' }) : textReply('Done without waiting.')
  }, async (request) => {
    if (request.op === 'prepare') return plan({
      remoteTools: [{ name: 'search_models', description: 'Search.', parameters: { type: 'object', properties: {} }, agent: 'scout' }],
      subagents: [{ id: 'scout', label: 'Model scout', instructions: 'You scout models.', start: { name: 'scout_models', description: 'Start.' }, report: { name: 'scout_report', description: 'Report.' } }],
    })
    if (request.op === 'tool') { await release.promise; return { output: {}, activity: [] } }
    return { ok: true }
  })
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    release.resolve()
    const task = (w.finished('t1') as AgentTurnOutcome).trace.find((entry) => entry.kind === 'task')
    assert(task?.kind === 'task' && task.status === 'cancelled' && task.finishedAt !== null, JSON.stringify(task))
  } finally { await w.close() }
})

test('with a Request template the system prompt is the same every turn; state, conversation and request go in the user message', async () => {
  const bodies: { messages: { role: string; content: unknown }[] }[] = []
  let turn = 0
  const w = await world((body) => { bodies.push(body); return textReply('ok') }, (request) => {
    if (request.op !== 'prepare') return { ok: true }
    turn++
    return plan({
      templates: { instructions: '{{agent}}\n\n{{tools}}', conversation: 'Recent:\n{{recent}}', request: '{{state}}\n\n{{conversation}}\n\nNew request:\n{{request}}', compaction: 'Summarize {{agent}}: {{keep}}.', compactionRequest: 'Previous: {{summary}}\nNew:\n{{messages}}', steer: '' },
      state: `Images in the gallery: ${turn}`, remoteTools: [],
    })
  })
  try {
    w.submit('t1')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    w.submit('t2')
    await waitFor(() => Boolean(w.finished('t2')), 5000)
    const system = (body: typeof bodies[number]) => String(body.messages.find((message) => message.role === 'system')?.content ?? '')
    const user = (body: typeof bodies[number]) => JSON.stringify(body.messages.filter((message) => message.role === 'user').map((message) => message.content))
    assertEquals(system(bodies[0]), system(bodies[1]))
    assert(system(bodies[0]).includes('You design heroes.') && !system(bodies[0]).includes('Images in the gallery') && !system(bodies[0]).includes('user: hello'), system(bodies[0]))
    assert(user(bodies[0]).includes('Images in the gallery: 1') && user(bodies[0]).includes('user: hello') && user(bodies[0]).includes('New request:') && user(bodies[0]).includes('Make the armour gothic.'), user(bodies[0]))
    assert(user(bodies[1]).includes('Images in the gallery: 2'), user(bodies[1]))
  } finally { await w.close() }
})

test('turns of one session queue in order; other workspaces see none of them', async () => {
  const hold = deferred()
  let first = true
  const w = await world(async () => {
    if (first) { first = false; await hold.promise }
    return textReply('ok')
  }, (request) => request.op === 'prepare' ? plan({ remoteTools: [] }) : { ok: true })
  try {
    w.submit('a')
    const view = w.submit('b')
    assertEquals(view.queued.map((item) => item.turnId), ['b'])
    assertEquals(w.turns.sessions('ws-2'), [])
    assert(w.turns.session('ws-1', 'hero-designer:h1')?.queued.length === 1)
    assertEquals(await w.turns.cancelTurn('ws-2', 'b'), null)
    hold.resolve()
    await waitFor(() => Boolean(w.finished('b')), 5000)
    assertEquals(w.calls.filter((call) => call.op === 'prepare').map((call) => call.turnId), ['a', 'b'])
  } finally { await w.close() }
})

test('cancelling a turn cancels its tool call and the waiting turns, and leaves its child jobs running', async () => {
  const toolStarted = deferred()
  const w = await world(() => toolReply('set_section', { value: 'x' }), async (request) => {
    if (request.op === 'prepare') return plan()
    if (request.op === 'tool') { toolStarted.resolve(); await new Promise((resolve) => setTimeout(resolve, 3000)); return { output: 'late', activity: [] } }
    return { ok: true }
  })
  try {
    w.submit('run')
    w.submit('waiting')
    await toolStarted.promise
    w.childJobs.push({ id: 'img-1', workspaceId: 'ws-1', parentId: 'run', lane: 'comfyui', worker: 'comfyui', state: 'running', queuedAt: 0, startedAt: 0, finishedAt: null, progress: null, error: null, retryable: false, collected: false })
    await w.turns.cancelSession('ws-1', 'hero-designer:h1')
    assertEquals(w.finished('run')?.phase, 'cancelled')
    assert(w.finished('waiting')?.ran === false && w.finished('waiting')?.error === 'Cancelled before it ran.')
    assertEquals(w.cancelled, [], 'the renders the turn started keep running')
    await waitFor(() => w.calls.some((call) => call.op === 'cancel' && call.turnId === 'run'))
    assert(!w.calls.some((call) => call.op === 'prepare' && call.turnId === 'waiting'), 'a cancelled waiting turn never starts')
  } finally { await w.close() }
})

test('an outgrown conversation is compacted before the turn and the summary is reported to the app', async () => {
  const systems: string[] = []
  const w = await world((body) => {
    const system = String(body.messages[0]?.content ?? '')
    systems.push(system)
    return system.startsWith('Summarize') ? textReply('They chose plate.') : textReply('Answer.')
  }, (request) => request.op === 'prepare'
    ? plan({ remoteTools: [], conversation: { summary: '', messages: ['a', 'b', 'c', 'd'].map((id) => ({ id, line: `user: ${id.repeat(200)}` })) }, limits: { ...plan().limits, conversationBudget: 100 } })
    : { ok: true })
  try {
    w.submit('c1')
    await waitFor(() => Boolean(w.finished('c1')), 5000)
    const compacted = w.calls.find((call) => call.op === 'compacted') as Extract<ToolProviderRequest, { op: 'compacted' }>
    assert(compacted && compacted.summary === 'They chose plate.' && compacted.through === 'b', JSON.stringify(compacted))
    assert(systems.at(-1)!.includes('Summary: They chose plate.'))
  } finally { await w.close() }
})

test('a model that is not configured fails the turn with a reason and never falls back', async () => {
  const w = await world(() => textReply('never'), (request) => request.op === 'prepare' ? plan({ model: { ...plan().model, provider: 'missing' } }) : { ok: true })
  try {
    w.submit('m1')
    await waitFor(() => Boolean(w.finished('m1')), 5000)
    assert(w.finished('m1')?.phase === 'error' && /Unknown provider/.test(w.finished('m1')?.error ?? ''))
  } finally { await w.close() }
})

test('a turn submission accepts a signed capability token that carries its scope', async () => {
  const { parseAgentTurnSubmit } = await import('../contracts/agents.ts')
  const token = `${'p'.repeat(700)}.${'s'.repeat(43)}`
  const parsed = parseAgentTurnSubmit({ turnId: 't', workspaceId: 'w', sessionId: 's', profileId: 'p', subjectId: 'x', messageId: 'm', text: 'hi', provider: { token } })
  assertEquals(parsed.provider.token, token)
})

test('a plan without the image fields parses with defaults; malformed images are rejected', () => {
  const raw = plan() as unknown as Record<string, unknown>
  delete (raw.model as Record<string, unknown>).images
  delete raw.images
  delete (raw.limits as Record<string, unknown>).imageTokens
  const parsed = parseAgentTurnPlan(raw)
  assertEquals(parsed.model.images, false)
  assertEquals(parsed.images, [])
  assertEquals(parsed.limits.imageTokens, 1024)

  const withImages = parseAgentTurnPlan({ ...plan(), model: { ...plan().model, images: true }, images: [{ data: 'YWJj', mimeType: 'image/png' }] })
  assertEquals(withImages.model.images, true)
  assertEquals(withImages.images, [{ data: 'YWJj', mimeType: 'image/png' }])

  const takesImages = { ...plan().model, images: true }
  let threw = false
  try { parseAgentTurnPlan({ ...plan(), model: takesImages, images: [{ data: '', mimeType: 'image/png' }] }) } catch { threw = true }
  assert(threw, 'an empty data field is rejected')
  threw = false
  try { parseAgentTurnPlan({ ...plan(), model: takesImages, images: [{ data: 'YWJj', mimeType: 'text/plain' }] }) } catch { threw = true }
  assert(threw, 'a non-image mime type is rejected')
})

test('a plan is forwarded no pictures when its model takes no images, even malformed ones', () => {
  // model.images: false (the default) drops the message's own pictures without even checking their shape.
  const parsed = parseAgentTurnPlan({ ...plan(), images: [{ data: '', mimeType: 'image/png' }, { data: 'YWJj', mimeType: 'text/plain' }] })
  assertEquals(parsed.model.images, false)
  assertEquals(parsed.images, [])
})

test('loopModel sets the pi-ai model input from the plan\'s image capability', () => {
  const config: ProxyConfig = { ...runtimeConfig(), revision: 'r', agents: {}, browser: null, providers: [{ id: 'custom-local', label: 'Local', baseUrl: 'http://x/v1', apiKey: null, api: 'openai-completions', parallel: false, maxParallel: 1, enabled: true }] }
  const without = loopModel({ selfUrl: () => 'http://self', token: 't', config: () => config }, { sessionId: 's', workspaceId: 'w', turnId: 't1', plan: plan().model })
  assertEquals(without.entry.input, ['text'])
  const withImages = loopModel({ selfUrl: () => 'http://self', token: 't', config: () => config }, { sessionId: 's', workspaceId: 'w', turnId: 't2', plan: { ...plan().model, images: true } })
  assertEquals(withImages.entry.input, ['text', 'image'])
})

test('a turn with attached pictures sends them with the first message, and a tool-result image comes back on the next request', async () => {
  const requests: { messages: { role: string; content: unknown }[] }[] = []
  let step = 0
  const w = await world((body) => {
    requests.push(body)
    return step++ === 0 ? toolReply('set_section', { value: 'x' }) : textReply('ok')
  }, (request) => {
    if (request.op === 'prepare') return plan({ model: { ...plan().model, images: true }, images: [{ data: 'YWJj', mimeType: 'image/png' }] })
    if (request.op === 'tool') return { output: { ok: true }, activity: [], images: [{ data: 'ZGVm', mimeType: 'image/jpeg' }, { data: '', mimeType: 'image/png' }, { mimeType: 'image/png' }] }
    return { ok: true }
  })
  try {
    w.submit('img1')
    await waitFor(() => Boolean(w.finished('img1')), 5000)
    assertEquals(w.finished('img1')?.phase, 'complete')
    const firstUser = requests[0].messages.find((message) => message.role === 'user')
    const firstContent = firstUser?.content as { type: string; image_url?: { url: string } }[]
    assert(Array.isArray(firstContent) && firstContent.some((part) => part.type === 'image_url' && part.image_url?.url === 'data:image/png;base64,YWJj'), JSON.stringify(firstContent))
    const second = requests[1].messages
    const toolImage = second.flatMap((message) => Array.isArray(message.content) ? message.content as { type: string; image_url?: { url: string } }[] : [])
      .some((part) => part.type === 'image_url' && part.image_url?.url === 'data:image/jpeg;base64,ZGVm')
    assert(toolImage, 'the tool-result image, but not the malformed entries, reaches the model')
  } finally { await w.close() }
})

test('a tool result\'s pictures never reach the model when the plan says its model takes no images', async () => {
  const requests: { messages: { role: string; content: unknown }[] }[] = []
  let step = 0
  const w = await world((body) => {
    requests.push(body)
    return step++ === 0 ? toolReply('set_section', { value: 'x' }) : textReply('ok')
  }, (request) => {
    if (request.op === 'prepare') return plan()
    if (request.op === 'tool') return { output: { ok: true }, activity: [], images: [{ data: 'ZGVm', mimeType: 'image/jpeg' }] }
    return { ok: true }
  })
  try {
    w.submit('img2')
    await waitFor(() => Boolean(w.finished('img2')), 5000)
    assertEquals(w.finished('img2')?.phase, 'complete')
    const hasImage = requests.flatMap((request) => request.messages).flatMap((message) => Array.isArray(message.content) ? message.content as { type: string }[] : []).some((part) => part.type === 'image_url')
    assert(!hasImage, 'no picture reaches the model when its plan carries no image capability')
  } finally { await w.close() }
})

test('a look-and-retry turn has no step limit: pictures stay until the context would overflow, then the oldest make room', async () => {
  const PICTURE = 1000, TEXT = 100
  // a model server that views a new picture every answer and counts its context like a real one: text plus pictures shown
  const count = (messages: Message[]) => messages.reduce((total, message) => total + TEXT + (Array.isArray(message.content) ? message.content.filter((part) => part.type === 'image').length * PICTURE : 0), 0)
  let answers = 0
  let shownAtFirstDrop: number | null = null
  const streams = {
    streamSimple: (_entry: unknown, context: { messages: Message[] }) => {
      answers++
      const shown = context.messages.flatMap((message) => Array.isArray(message.content) ? message.content.filter((part) => part.type === 'image') : []).length
      if (shownAtFirstDrop === null && context.messages.some((message) => Array.isArray(message.content) && message.content.some((part) => part.type === 'text' && part.text.includes('make room')))) shownAtFirstDrop = shown
      const message = { role: 'assistant', content: [{ type: 'toolCall', id: `call-${answers}`, name: 'view_image', arguments: {} }], stopReason: 'toolUse', usage: { totalTokens: count(context.messages) + TEXT }, timestamp: 0 }
      return { async *[Symbol.asyncIterator]() {}, result: async () => message }
    },
  }
  const model = { entry: {}, streams, apiKey: () => '', label: 'fake' } as unknown as LoopModel
  const tool: LoopTool = { name: 'view_image', description: '', parameters: {}, run: async () => ({ text: '{}', images: [{ data: 'x', mimeType: 'image/png' }] }) }
  const window = 80_000
  let context = 0
  const error = await runLoop(model, {
    system: '', prompt: 'keep trying', images: [{ data: 'reference', mimeType: 'image/png' }], tools: [tool], signal: new AbortController().signal,
    contextWindow: window, answerTokens: 500, startTokens: 200, estimate: { charactersPerToken: 4, imageTokens: PICTURE },
    onContext: (tokens) => { context = tokens }, onText: () => {}, onReasoning: () => {},
  }).catch((reason) => reason)
  assert(error instanceof ContextFullError, String(error))
  assert(answers > 256, `ran ${answers} answers, past any step limit`)
  assert(shownAtFirstDrop !== null && shownAtFirstDrop > 60, `pictures were kept until the window was nearly full (${shownAtFirstDrop} shown when the first one left)`)
  assert(context <= window && error.tokens + 500 > window, 'it stopped only when the text alone no longer fit')
})

test('dropping a picture leaves a note and never touches the request\'s own attachments', () => {
  const picture = (data: string) => ({ type: 'image' as const, data, mimeType: 'image/png' })
  const result = (data: string): Message => ({ role: 'toolResult', toolCallId: data, toolName: 'view_image', content: [{ type: 'text', text: data }, picture(data)], isError: false, timestamp: 0 })
  const messages: Message[] = [{ role: 'user', content: [{ type: 'text', text: 'like this' }, picture('reference')], timestamp: 0 }, result('a'), result('b')]
  assert(dropOldestImage(messages) && dropOldestImage(messages) && !dropOldestImage(messages))
  const images = (message: Message) => Array.isArray(message.content) ? message.content.flatMap((part) => part.type === 'image' ? [part.data] : []) : []
  assertEquals(messages.map(images), [['reference'], [], []])
  assert((messages[1].content as { text?: string }[])[1].text!.includes('view the image again'))
})

test('the live window drops old thinking but keeps the newest, and collapses old tool results to their brief', () => {
  const thinking = (text: string) => ({ type: 'thinking' as const, thinking: text })
  const call = (id: string) => ({ type: 'toolCall' as const, id, name: 'look', arguments: {} })
  const result = (id: string, text: string): Message => ({ role: 'toolResult', toolCallId: id, toolName: 'look', content: [{ type: 'text', text }], isError: false, timestamp: 0 })
  // assistant messages carry only what the window functions read (no usage, api or model)
  const messages = [
    { role: 'user', content: 'start', timestamp: 0 },
    { role: 'assistant', content: [thinking('first thought'), call('a')], stopReason: 'toolUse', timestamp: 0 },
    result('a', JSON.stringify({ brief: 'short a', detail: 'x'.repeat(50) })),
    { role: 'assistant', content: [thinking('second thought'), call('b')], stopReason: 'toolUse', timestamp: 0 },
    result('b', 'y'.repeat(50)),
    { role: 'assistant', content: [thinking('newest thought'), call('c')], stopReason: 'toolUse', timestamp: 0 },
    result('c', 'z'.repeat(50)),
  ] as unknown as Message[]
  dropOldThinking(messages)
  const assistants = messages.filter((message): message is Extract<Message, { role: 'assistant' }> => message.role === 'assistant')
  assert(!assistants[0].content.some((part) => part.type === 'thinking') && !assistants[1].content.some((part) => part.type === 'thinking'), 'older thinking is dropped')
  assert(assistants[2].content.some((part) => part.type === 'thinking' && part.thinking === 'newest thought'), 'the newest step keeps its reasoning')
  collapseOldResults(messages, { fullResults: 1, briefChars: 10 })
  const texts = messages.filter((message) => message.role === 'toolResult').map((message) => (message.content[0] as { text: string }).text)
  assertEquals(texts[0], 'short a')
  assert(texts[1].length <= 11 && texts[1] !== 'y'.repeat(50), texts[1])
  assertEquals(texts[2], 'z'.repeat(50))
})

test('the live window lets exchanges older than keepExchanges leave the request, keeping the request and the user\'s steering', () => {
  const call = (id: string) => ({ type: 'toolCall' as const, id, name: 'generate', arguments: { prompt: `prompt ${id}` } })
  const result = (id: string): Message => ({ role: 'toolResult', toolCallId: id, toolName: 'generate', content: [{ type: 'text', text: `made ${id}` }], isError: false, timestamp: 0 })
  const steer = { role: 'user', content: 'make them all at night', timestamp: 0 } as Message
  const messages = [
    { role: 'user', content: 'keep going and learn', timestamp: 0 },
    { role: 'assistant', content: [call('a')], stopReason: 'toolUse', timestamp: 0 }, result('a'),
    steer,
    { role: 'assistant', content: [call('b')], stopReason: 'toolUse', timestamp: 0 }, result('b'),
    { role: 'user', content: 'A loop is still running: generate.', timestamp: 0 },
    { role: 'assistant', content: [call('c')], stopReason: 'toolUse', timestamp: 0 }, result('c'),
    { role: 'assistant', content: [call('d')], stopReason: 'toolUse', timestamp: 0 }, result('d'),
  ] as unknown as Message[]
  const omitted = { count: 0, note: null as Message | null }
  const removed = dropOldExchanges(messages, 2, new Set([steer]), omitted)
  assert(removed.characters > 0 && omitted.count === 2, `${removed.characters} ${omitted.count}`)
  assertEquals(messages[0].content, 'keep going and learn')
  assert(String(messages[1].content).includes('2 earlier steps'), String(messages[1].content))
  assertEquals(messages[2], steer)
  const calls = messages.filter((message) => message.role === 'assistant').map((message) => (message.content as { id: string }[])[0].id)
  assertEquals(calls, ['c', 'd'])
  assert(!messages.some((message) => message.role === 'toolResult' && ['a', 'b'].includes(message.toolCallId)), 'their results leave with them')
  // a later trim updates the one note instead of adding another
  messages.push({ role: 'assistant', content: [call('e')], stopReason: 'toolUse', timestamp: 0 } as unknown as Message, result('e'))
  dropOldExchanges(messages, 2, new Set([steer]), omitted)
  assertEquals(messages.filter((message) => message.role === 'user' && String(message.content).includes('earlier step')).length, 1)
  assert(String(messages[1].content).includes('3 earlier steps'), String(messages[1].content))
})

test('a turn with the live window adds a fresh State each request without touching what was sent before, and nudges on pending work once', async () => {
  const bodies: { messages: { role: string; content: unknown }[] }[] = []
  let step = 0
  let stateCalls = 0
  const w = await world((body) => {
    bodies.push(body)
    const at = step++
    if (at === 0) return toolReply('set_section', { value: 'a' })
    if (at === 1) return toolReply('set_section', { value: 'b' })
    if (at === 2) return textReply('Almost done.')
    return textReply('Really done.')
  }, (request) => {
    if (request.op === 'prepare') return plan({ limits: { ...plan().limits, window: { fullResults: 1, briefChars: 20, nudges: 1 } } })
    if (request.op === 'tool') return { output: { ok: true }, activity: [] }
    return { ok: true }
  }, () => { stateCalls++; return { state: `State ${stateCalls}`, pending: stateCalls <= 2 ? 'Finish the task.' : null } })
  try {
    w.submit('w1')
    await waitFor(() => Boolean(w.finished('w1')), 5000)
    const outcome = w.finished('w1') as AgentTurnOutcome
    assertEquals(outcome.phase, 'complete')
    assertEquals(outcome.response, 'Really done.')
    assertEquals(stateCalls, 3)
    assertEquals(bodies.length, 4)
    assert(!JSON.stringify(bodies[0].messages).includes('<state>'), 'the first request carries no refresh yet')
    assert(JSON.stringify(bodies[1].messages).includes('<state>State 1</state>'), 'later requests carry the refreshed State')
    const last = (body: { messages: { role: string; content: unknown }[] }) => JSON.stringify(body.messages.at(-1))
    assert(last(bodies[2]).includes('<state>State 2</state>'), 'the newest State comes last')
    // the State rides at the end of the tool result just in: a user message of its own reads as the user speaking again
    // (the model took "another" for a new request after every image it made)
    assertEquals(bodies[1].messages.at(-1)?.role, 'tool')
    assertEquals(bodies[2].messages.at(-1)?.role, 'tool')
    const opening = (content: unknown) => typeof content === 'string' ? content : (content as { text?: string }[])[0]?.text ?? ''
    const alone = bodies.flatMap((body) => body.messages).filter((message) => message.role === 'user' && /^\s*(<state>|\(An earlier State)/.test(opening(message.content)))
    assertEquals(alone.length, 0, 'no user message is only a State')
    // between batch trims the request only grows: everything the previous request sent is sent again unchanged, so the
    // model server's prompt cache covers it
    assertEquals(bodies[2].messages.slice(0, bodies[1].messages.length), bodies[1].messages)
    assert(JSON.stringify(bodies[3].messages).includes('Finish the task.'), 'the pending note nudges the model once')
    assertEquals(w.calls.filter((call) => call.op === 'state').length, 3)
  } finally { await w.close() }
})

test('a plan carries every think level, a speed and the model\'s level names; loopModel hands them to pi-ai', () => {
  const tuned = parseAgentTurnPlan({ ...plan(), model: { ...plan().model, reasoning: true, effort: 'max', speed: 'priority', thinkingLevelMap: { off: 'none', minimal: null, xhigh: 'xhigh', max: 'max' } } })
  assertEquals([tuned.model.effort, tuned.model.speed], ['max', 'priority'])
  for (const bad of [{ effort: 'turbo' }, { speed: 'warp' }, { thinkingLevelMap: { ultra: 'x' } }, { thinkingLevelMap: { low: 3 } }]) {
    let threw = false
    try { parseAgentTurnPlan({ ...plan(), model: { ...plan().model, ...bad } }) } catch { threw = true }
    assert(threw, `rejects ${JSON.stringify(bad)}`)
  }
  const config: ProxyConfig = { ...runtimeConfig(), revision: 'r', agents: {}, browser: null, providers: [{ id: 'custom-local', label: 'Local', baseUrl: 'http://x/v1', apiKey: null, api: 'openai-completions', parallel: false, maxParallel: 1, enabled: true }] }
  const model = loopModel({ selfUrl: () => 'http://self', token: 't', config: () => config }, { sessionId: 's', workspaceId: 'w', turnId: 't3', plan: tuned.model })
  assertEquals(model.serviceTier, 'priority')
  assertEquals((model.entry as { thinkingLevelMap?: unknown }).thinkingLevelMap, { off: 'none', minimal: null, xhigh: 'xhigh', max: 'max' })
})

/**
 * A client that keeps the connection after its fetch is aborted (what Bun's fetch can do with a POST): for requests to
 * Conductor's provider routes the abort only rejects the caller, and the transport goes on. Returns the restore.
 */
function holdConnections(): () => void {
  const real = globalThis.fetch
  globalThis.fetch = ((input: Request | URL | string, init?: RequestInit) => {
    const signal = init?.signal
    if (!signal || !/\/s\/[^/]+\/p\/[^/]+\//.test(String(input instanceof Request ? input.url : input))) return real(input, init)
    const { signal: _, ...rest } = init
    return new Promise<Response>((resolve, reject) => {
      if (signal.aborted) return reject(signal.reason)
      signal.addEventListener('abort', () => reject(signal.reason), { once: true })
      real(input, rest).then((response) => {
        const reader = response.body!.getReader()
        let outer!: ReadableStreamDefaultController<Uint8Array>
        const body = new ReadableStream<Uint8Array>({
          start(controller) { outer = controller },
          pull: async (controller) => { const next = await reader.read(); if (next.done) controller.close(); else controller.enqueue(next.value) },
        })
        signal.addEventListener('abort', () => { try { outer.error(signal.reason) } catch { /* already closed */ } }, { once: true })
        resolve(new Response(body, { status: response.status, headers: response.headers }))
      }, reject)
    })
  }) as typeof fetch
  return () => { globalThis.fetch = real }
}

/** A streamed reply that sends its first chunks, then holds the connection open until `release`. */
function hangingReply(chunks: Chunk[], release: Promise<void>): Response {
  const encoder = new TextEncoder()
  return new Response(new ReadableStream<Uint8Array>({
    async start(controller) {
      controller.enqueue(encoder.encode(chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join('')))
      await release
      try { controller.close() } catch { /* the client left */ }
    },
  }), { headers: { 'content-type': 'text/event-stream' } })
}

const requestsOf = (w: { queue: { snapshot(): { requests: { state: string; error: string | null; source: { kind: string } }[] } } }) => w.queue.snapshot().requests

test('a turn stopped while the model is silent ends its request in the queue although the connection stays open', async () => {
  const release = deferred()
  const restore = holdConnections()
  const w = await world(async () => { await release.promise; return textReply('late') }, (request) => request.op === 'prepare' ? plan() : { ok: true })
  try {
    w.submit('t1')
    await waitFor(() => requestsOf(w).some((request) => request.state === 'running'), 5000)
    await w.turns.cancelSession('ws-1', 'hero-designer:h1')
    await waitFor(() => requestsOf(w).every((request) => request.state === 'cancelled'), 3000)
    assertEquals(requestsOf(w)[0].error, 'The app stopped waiting')
  } finally { release.resolve(); restore(); await w.close() }
})

test('a step cut short ends its own request and no other request of the session', async () => {
  const loopGo = deferred()
  const askGo = deferred()
  const hold = deferred()
  const restore = holdConnections()
  let steps = 0
  const looping = 'I should check the armour plates again.\n'.repeat(30)
  const w = await world((body) => {
    if (JSON.stringify(body.messages).includes('You judge images')) return askGo.promise.then(() => textReply('{"score": 7}'))
    if (steps++ > 0) return textReply('Done.')
    return loopGo.promise.then(() => hangingReply([{ ...base('k'), choices: [{ index: 0, delta: { role: 'assistant', reasoning_content: looping }, finish_reason: null }] }], hold.promise))
  }, (request) => request.op === 'prepare' ? plan() : { ok: true }, undefined,
  (url) => ({ id: 'custom-local', label: 'Local', baseUrl: `${url}/v1`, apiKey: null, api: 'openai-completions', parallel: true, maxParallel: 4, enabled: true }))
  try {
    w.submit('t1')
    await waitFor(() => requestsOf(w).some((request) => request.state === 'running'), 5000)
    const question = w.turns.ask('t1', { workspaceId: 'ws-1', system: 'You judge images.', prompt: 'Judge this.' })
    await waitFor(() => requestsOf(w).filter((request) => request.state === 'running').length === 2, 5000)
    loopGo.resolve()
    await waitFor(() => requestsOf(w).some((request) => request.state === 'cancelled'), 5000)
    const cancelled = requestsOf(w).filter((request) => request.state === 'cancelled')
    assertEquals(cancelled.length, 1, 'only the cut step ends')
    assert(!requestsOf(w).some((request) => request.state === 'running' && request.error), 'the question goes on')
    askGo.resolve()
    assertEquals(await question, '{"score": 7}')
    await waitFor(() => Boolean(w.finished('t1')), 5000)
    assertEquals(requestsOf(w).filter((request) => request.state === 'cancelled').length, 1)
  } finally { hold.resolve(); askGo.resolve(); loopGo.resolve(); restore(); await w.close() }
})

const unavailable = (status: number) => Object.assign(new Error('Bad Gateway'), { status })

test('a turn rides out the app not answering: its view says so, and the turn goes on once the app is back', async () => {
  let prepares = 0
  const w = await world(() => textReply('Done.'), (request) => {
    if (request.op === 'prepare') { if (++prepares < 3) throw unavailable(502); return plan() }
    return { ok: true }
  })
  try {
    w.submit('outage')
    await waitFor(() => w.turns.session('ws-1', 'hero-designer:h1')?.turn?.activity.some((item) => item.label === 'AIStudio is not answering; trying again' && item.status === 'running') ?? false, 3000)
    await waitFor(() => Boolean(w.finished('outage')), 5000)
    const outcome = w.finished('outage') as AgentTurnOutcome
    assertEquals(outcome.phase, 'complete')
    assertEquals(prepares, 3)
    assertEquals(outcome.activity.find((item) => item.kind === 'notice')?.status, 'done')
  } finally { await w.close() }
})

test('a finished turn\'s outcome is offered again until the app is back to save it', async () => {
  let finishes = 0
  const w = await world(() => textReply('Saved.'), (request) => {
    if (request.op === 'prepare') return plan()
    if (request.op === 'finish' && ++finishes < 3) throw unavailable(finishes === 1 ? 503 : 500)
    return { ok: true }
  })
  try {
    w.submit('late')
    await waitFor(() => finishes === 3, 8000)
    await waitFor(() => w.turns.session('ws-1', 'hero-designer:h1')?.turn?.running === false && w.turns.session('ws-1', 'hero-designer:h1')?.turn?.phase === 'complete', 2000)
    assertEquals(w.turns.session('ws-1', 'hero-designer:h1')?.turn?.error, null)
  } finally { await w.close() }
})

test('an outcome the app never takes stays on the session with an error saying it was not saved', async () => {
  const w = await world(() => textReply('Lost?'), (request) => {
    if (request.op === 'prepare') return plan()
    if (request.op === 'finish') throw unavailable(502)
    return { ok: true }
  }, undefined, undefined, { finishRetryMs: 1500 })
  try {
    w.submit('lost')
    await waitFor(() => w.turns.session('ws-1', 'hero-designer:h1')?.turn?.phase === 'error', 5000)
    const turn = w.turns.session('ws-1', 'hero-designer:h1')?.turn
    assertEquals(turn?.response, 'Lost?')
    assert(turn?.error?.startsWith('The turn\'s result could not be saved in AIStudio'), String(turn?.error))
  } finally { await w.close() }
})

test('a custom Anthropic Messages provider routes to /v1/messages, strips the relay placeholder key when keyless and sends positive max_tokens', async () => {
  const seen: { path: string; apiKey: string | null; maxTokens: unknown; model: unknown }[] = []
  const anthropicSse = (text: string) => new Response([
    `event: message_start\ndata: ${JSON.stringify({ type: 'message_start', message: { id: 'msg_1', type: 'message', role: 'assistant', model: 'local-model', content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 12, output_tokens: 0 } } })}`,
    `event: content_block_start\ndata: ${JSON.stringify({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } })}`,
    `event: content_block_delta\ndata: ${JSON.stringify({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text } })}`,
    `event: content_block_stop\ndata: ${JSON.stringify({ type: 'content_block_stop', index: 0 })}`,
    `event: message_delta\ndata: ${JSON.stringify({ type: 'message_delta', delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 5 } })}`,
    `event: message_stop\ndata: ${JSON.stringify({ type: 'message_stop' })}`,
  ].join('\n\n') + '\n\n', { headers: { 'content-type': 'text/event-stream' } })
  const w = await world((body, request) => {
    const raw = body as unknown as { max_tokens?: unknown; model?: unknown }
    seen.push({ path: new URL(request.url).pathname, apiKey: request.headers.get('x-api-key'), maxTokens: raw.max_tokens, model: raw.model })
    return anthropicSse('Hello from Anthropic custom server.')
  }, (request) => {
    if (request.op === 'prepare') return plan({ model: { provider: 'custom-local', model: 'local-model', contextWindow: 524288, maxOutput: null, reasoning: false, images: false } })
    return { ok: true }
  }, undefined, (url) => ({ id: 'custom-local', label: 'Local Server', baseUrl: url, apiKey: null, api: 'anthropic-messages', parallel: true, maxParallel: 2, enabled: true }))
  try {
    w.submit('anth-1')
    await waitFor(() => Boolean(w.finished('anth-1')), 5000)
    const outcome = w.finished('anth-1') as AgentTurnOutcome
    assertEquals(outcome.phase, 'complete', String(outcome.error))
    assertEquals(outcome.response, 'Hello from Anthropic custom server.')
    assertEquals(seen.length, 1)
    assertEquals(seen[0].path, '/v1/messages')
    assertEquals(seen[0].apiKey, null, 'placeholder key never reaches a keyless Anthropic upstream')
    assertEquals(seen[0].model, 'local-model')
    assert(typeof seen[0].maxTokens === 'number' && seen[0].maxTokens > 0, String(seen[0].maxTokens))
  } finally { await w.close() }
})

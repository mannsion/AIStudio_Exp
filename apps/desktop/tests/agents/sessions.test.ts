import { tmpdir } from 'node:os'
import { mkdtemp, readFile, rm, stat } from 'node:fs/promises'
import { test } from 'bun:test'
import { TEST_POLICIES, TEST_CATALOG, TEST_CREATION_SETTINGS, TEST_CONDUCTOR_POLICY, TEST_APP_SETTINGS as DEFAULT_APP_SETTINGS, testWorkspaceConfiguration } from '../support/settings.ts'
import { join } from 'node:path'
import { createConfigStore } from '../../../../infrastructure/conductor/server/config.ts'
import { createHandler } from '../../../../infrastructure/conductor/server/handler.ts'
import { createQueue } from '../../../../infrastructure/conductor/server/queue.ts'
import { createJobStore } from '../../../../infrastructure/conductor/server/jobs/store.ts'
import { observeJobs, type EventPublisher } from '../../../../infrastructure/conductor/server/events/publisher.ts'
import { publish, resetBusForTests } from '../../src/server/events/bus.ts'
import type { EventScope, EventTopic } from '../../src/lib/events/contract.ts'
import { createTurnHost } from '../../../../infrastructure/conductor/server/agents/turns.ts'
import type { ProxyConfig } from '../../../../infrastructure/conductor/server/types.ts'
import type { AppSettings } from '../../src/lib/app-settings.ts'
import type { AppPolicies } from '../../src/lib/policies/schema.ts'
import { createAiProxyClient } from '../../src/server/ai-proxy/client.ts'
import { createAgentServices } from '../../src/server/agents/services.ts'
import { createMakeBackend } from '../../src/plugins/image-edit/make/server/module.ts'
import { createAgentSessions } from '../../src/server/agents/sessions.ts'
import { createAgentTurnClient } from '../../src/server/agents/conductor.ts'
import { toolProviderResponse } from '../../src/server/agents/provider.ts'
import { loadWorkflow } from '../../src/server/comfy/workflows.ts'
import { createScratchJobs } from '../../src/plugins/image-edit/make/server/session-jobs.ts'
import { scopeView } from '../../src/plugins/image-edit/make/server/session-setup.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { createSessionsAgentStore, type SessionsAgentStore } from '../../src/plugins/image-edit/make/server/sessions-agent-store.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'
import { QWEN_ENGINE, recipeInference as defaultImageInference, testDocs } from '../support/agent-docs.ts'

/**
 * Agent sessions end to end: the app's thin session client submits turns to an
 * in-process Conductor, whose turn host runs the loop (model calls through its
 * own queue lanes to a fake OpenAI-compatible model) and calls the app's tool
 * provider over HTTP with each turn's capability token; temporary stores and a
 * fake ComfyUI behind Conductor's job lane.
 */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const PNG = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='), (c) => c.charCodeAt(0))

function stream(events: unknown[]) {
  return new Response(`${events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('')}data: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
}
const chunk = (call: string) => ({ id: call, object: 'chat.completion.chunk', created: 0, model: 'test-model' })
const toolCall = (name: string, data: unknown) => {
  const id = crypto.randomUUID()
  return stream([
    { ...chunk(id), choices: [{ index: 0, delta: { role: 'assistant', tool_calls: [{ index: 0, id, type: 'function', function: { name, arguments: JSON.stringify(data) } }] }, finish_reason: null }] },
    { ...chunk(id), choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }], usage: { prompt_tokens: 100, completion_tokens: 20 } },
  ])
}
const reply = (text: string) => stream([{ ...chunk(crypto.randomUUID()), choices: [{ index: 0, delta: { role: 'assistant', content: text }, finish_reason: 'stop' }] }])

type Script = (body: { messages: { role: string; content: unknown }[] }) => Response | Promise<Response>

/** A temporary world: fake model, in-process proxy, stores and sessions engine. */
async function world(script: Script, options: { provider?: 'venice' | 'custom-local'; delayMs?: number; policies?: AppPolicies; onImageRun?: () => void; sessionsAgent?: (store: SessionsAgentStore) => SessionsAgentStore } = {}) {
  const provider = options.provider ?? 'venice'
  const policies = options.policies ?? TEST_POLICIES
  const configuration = async () => ({ ...await testWorkspaceConfiguration(), policies })
  let active = 0
  let peak = 0
  const upstream = Bun.serve({ hostname: '127.0.0.1', port: 0, idleTimeout: 0, fetch: async (request) => {
    if (request.method === 'GET') return Response.json({ data: [{ id: 'test-model', meta: { n_ctx: 32000 } }] })
    active++
    peak = Math.max(peak, active)
    try {
      const body = await request.json()
      if (options.delayMs) await new Promise((done) => setTimeout(done, options.delayMs))
      return await script(body)
    } finally {
      active--
    }
  } })
  const upstreamUrl = `http://127.0.0.1:${upstream.port!}/v1`
  const token = 'test-proxy-token'
  const config = createConfigStore()
  const queue = createQueue({ config })
  const jobs = createJobStore()
  // Conductor's job events reach the app's bus, as they do through the event hub; image runs follow them.
  resetBusForTests()
  const bridge = { publishOnChange: (scope: string, topic: string, payload: unknown) => { publish(scope as EventScope, topic as EventTopic, payload) } } as unknown as EventPublisher
  const jobEvents = observeJobs(bridge, jobs, () => ['w-test'])
  let conductorUrl = ''
  const turns = createTurnHost({ selfUrl: () => conductorUrl, token, config: () => config.get(), agentPlugins: () => queue.plugins.host.agents(), jobs, cancelRequest: (key) => { queue.cancelKey(key) } })
  const proxyServer = Bun.serve({ hostname: '127.0.0.1', port: 0, idleTimeout: 0, fetch: createHandler({ token, config, queue, jobs, turns }) })
  conductorUrl = `http://127.0.0.1:${proxyServer.port!}`
  process.env['AISTUDIO_CONDUCTOR_URL'] = `http://127.0.0.1:${proxyServer.port!}`
  process.env['AISTUDIO_CONDUCTOR_TOKEN'] = token
  // A fake ComfyUI the real Conductor job lane submits to (prompt id echoed back, one history poll to completion).
  const fakeComfy = Bun.serve({ hostname: '127.0.0.1', port: 0, idleTimeout: 0, fetch: async (request) => {
    const u = new URL(request.url)
    if (u.pathname === '/prompt' && request.method === 'POST') {
      options.onImageRun?.()
      const body = await request.json().catch(() => ({})) as { prompt_id?: string }
      return Response.json({ prompt_id: body.prompt_id })
    }
    if (u.pathname.startsWith('/history/')) {
      const id = u.pathname.split('/').pop()
      return Response.json({ [id!]: { status: { status_str: 'success', completed: true }, outputs: { '15': { images: [{ filename: 'x.png', subfolder: '', type: 'temp' }] } } } })
    }
    if (u.pathname === '/queue') return Response.json({ queue_running: [], queue_pending: [] })
    if (u.pathname === '/view') return new Response(PNG, { headers: { 'content-type': 'image/png' } })
    if (u.pathname === '/upload/image') return Response.json({ name: 'up.png' })
    return Response.json({})
  } })
  // the in-process Conductor's one ComfyUI worker is the fake (a real Conductor learns its workers from its control status)
  jobs.workers([{ id: 'comfyui', url: `http://127.0.0.1:${fakeComfy.port!}`, up: true }])
  const proxyConfig: ProxyConfig = {
    revision: 'test', agents: {}, browser: null, policy: TEST_CONDUCTOR_POLICY, toolsets: {},
    providers: [
      { id: 'venice', label: 'Venice', baseUrl: upstreamUrl, apiKey: 'upstream-key', api: 'openai-completions', parallel: true, maxParallel: 4, enabled: true },
      { id: 'custom-local', label: 'Local', baseUrl: upstreamUrl, apiKey: null, api: 'openai-completions', parallel: false, maxParallel: 1, enabled: true },
    ],
  }
  // its own revision too: the default reads the app's global store, which a test never opens
  const baseProxy = createAiProxyClient(() => ({ baseUrl: `http://127.0.0.1:${proxyServer.port!}`, token }), async () => proxyConfig, async () => policies, async () => 'test')
  let configurations = 0
  const proxy = { ...baseProxy, ensureConfigured: async () => { configurations++; await baseProxy.ensureConfigured() } }

  const root = await mkdtemp(join(tmpdir(), 'aistudio-sessions-'))
  const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
  const images = createImageSessionStore(createDiskFileStore(root), () => {}, configuration)
  let seed = 1
  const comfy = {
    inference: async () => defaultImageInference(), policies: async () => policies, catalog: async () => TEST_CATALOG,
    workspaceId: () => 'w-test', loadWorkflow: (name: string) => loadWorkflow(name, directory),
    seed: () => ++seed,
  }
  const settings: AppSettings = structuredClone(DEFAULT_APP_SETTINGS)
  settings.providers.venice.enabled = true
  settings.customProviders = [{
    id: 'custom-local', label: 'Local', baseUrl: upstreamUrl, runtimeApi: 'openai-completions',
    apiKey: 'optional', models: 'listing', modelIds: [], enabled: true, parallel: false, maxParallel: 1,
  }]
  settings.agents['image-scratchpad'] = { provider, model: 'test-model', toolsets: {} }
  settings.agents['image-sessions'] = { provider, model: 'test-model', toolsets: {} }
  const sessionsAgentStore = (options.sessionsAgent ?? ((store) => store))(createSessionsAgentStore(createDiskFileStore(root), async () => structuredClone(policies)))
  const scratchJobs = createScratchJobs({ ...comfy, store: images })
  const services = await createAgentServices({
    backends: (current) => Promise.all([createMakeBackend({ images, scratchJobs }, current, sessionsAgentStore)]),
    proxy, settings: async () => settings, catalog: async () => TEST_CATALOG, policies: async () => structuredClone(policies), docs: async () => testDocs, imageInference: async () => defaultImageInference(),
    resolveImageInference: async () => defaultImageInference(),
  })
  let providerUrl = ''
  const sessions = createAgentSessions({
    services: async () => services, conductor: () => createAgentTurnClient(() => ({ baseUrl: conductorUrl, token })), workspace: () => 'w-test',
    providerUrl: () => providerUrl, key: `test.sessions.${crypto.randomUUID()}`,
  })
  const providerServer = Bun.serve({ hostname: '127.0.0.1', port: 0, idleTimeout: 0, fetch: (request) => toolProviderResponse(request, sessions.provider) })
  providerUrl = `http://127.0.0.1:${providerServer.port!}/api/internal/agents`
  return {
    sessions, images, proxy, root, settings, turns, peak: () => peak, configurations: () => configurations,
    async close() {
      await turns.drain()
      turns.stop()
      jobEvents.stop()
      await providerServer.stop(true)
      await proxyServer.stop(true)
      await fakeComfy.stop(true)
      await upstream.stop(true)
      await rm(root, { recursive: true, force: true })
    },
  }
}

async function settled(check: () => Promise<boolean>, timeoutMs = 20000) {
  const until = Date.now() + timeoutMs
  while (Date.now() < until) {
    if (await check()) return
    await new Promise((done) => setTimeout(done, 25))
  }
  throw new Error('Timed out waiting for the agent.')
}

/**
 * Whether this turn's tool call was answered: a tool result is in the request. (The live window refreshes the State as
 * the final user message after tool results, so the last message is not the tool result.)
 */
/** The messages since the current request (a session goes on from the previous turn's messages, so earlier turns' tool results are there too). */
const sinceRequest = <T extends { role: string }>(body: { messages: T[] }): T[] => body.messages.slice(body.messages.map((message) => message.role).lastIndexOf('user') + 1)
const answered = (body: { messages: { role: string }[] }) => sinceRequest(body).some((message) => message.role === 'tool')

/** A model that makes one image for each request, then answers. */
const imageMaker: Script = (body) => {
  if (answered(body)) return reply('Done.')
  const request = JSON.stringify(body.messages.findLast((message) => message.role === 'user')?.content ?? '')
  return toolCall('generate', { prompt: `The image is a painting for ${request.slice(0, 40)}.`, label: 'Painting' })
}

/** The sessions agent: "create <name>" makes a session, "delete <id>" removes one. */
const sessionsManager: Script = (body) => {
  if (answered(body)) return reply('Done.')
  const request = String(body.messages.findLast((message) => message.role === 'user')?.content ?? '')
  const create = /create (.+)$/.exec(request)
  if (create) return toolCall('create_session', { name: create[1].trim(), engine: 'Qwen 2.1', concept: 'elf concepts' })
  return toolCall('delete_session', { session: /delete (\S+)/.exec(request)![1] })
}

test('the agent refreshes proxy credentials before continuing after a tool call', async () => {
  const test = await world(sessionsManager)
  try {
    const workspace = crypto.randomUUID()
    await test.sessions.send({ profileId: 'image-sessions', subjectId: workspace, message: 'create Credential test' })
    await settled(async () => !test.sessions.busy('image-sessions', workspace))
    assert((await test.images.list()).some((session) => session.name === 'Credential test'), 'the tool call completed')
    assert(test.configurations() >= 2, 'initial submission and the state refresh must each ensure proxy configuration')
  } finally { await test.close() }
})

test('the sessions agent creates and deletes image sessions, its conversation kept in its own document', async () => {
  const test = await world(sessionsManager)
  try {
    const doomed = await test.images.create({ name: 'Old ideas', engine: QWEN_ENGINE })
    const workspace = crypto.randomUUID()
    await test.sessions.send({ profileId: 'image-sessions', subjectId: workspace, message: 'create Elf concepts' })
    await settled(async () => !test.sessions.busy('image-sessions', workspace))
    assert((await test.images.list()).some((session) => session.name === 'Elf concepts'), 'the agent created the session')
    await test.sessions.send({ profileId: 'image-sessions', subjectId: workspace, message: `delete ${doomed.id}` })
    await settled(async () => !test.sessions.busy('image-sessions', workspace))
    const names = (await test.images.list()).map((session) => session.name)
    assert(!names.includes('Old ideas') && names.includes('Elf concepts'), names.join())
    const conversation = JSON.parse(await readFile(join(test.root, `scratch/image-sessions/${workspace}/conversation.json`), 'utf8'))
    const requests = conversation.messages.filter((message: { role: string }) => message.role === 'user')
    assert(requests.length === 2 && requests.every((message: { status: string }) => message.status === 'done'), JSON.stringify(requests.map((message: { status: string; error: string }) => [message.status, message.error])))
    assert(requests[0].turn.activity[0].kind === 'create' && requests[1].turn.activity[0].kind === 'delete')
  } finally { await test.close() }
})

/** The sessions agent organizes a folder: a folder with a rule, a session in it, then the folder's rule is replaced. */
const organizer: Script = (body) => {
  const done = sinceRequest(body).filter((message) => message.role === 'tool').length
  if (done === 0) return toolCall('create_folder', { name: 'Elves', rules: 'pointed ears' })
  if (done === 1) return toolCall('create_session', { name: 'Elf rangers', engine: 'sdxl', concept: 'elf ranger character concepts', folder: 'Elves' })
  if (done === 2) return toolCall('set_rules', { rules: 'full body, a longbow', folder: 'Elves' })
  return reply('Done.')
}

test('the sessions agent makes a folder with a rule, a session in it, and replaces the folder\'s rules', async () => {
  const test = await world(organizer)
  try {
    const workspace = crypto.randomUUID()
    await test.sessions.send({ profileId: 'image-sessions', subjectId: workspace, message: 'organize the elves' })
    await settled(async () => !test.sessions.busy('image-sessions', workspace))
    const library = await test.images.library()
    const folder = library.folders.find((item) => item.name === 'Elves')
    assert(folder, `the folder exists: ${JSON.stringify(library.folders)}`)
    assert(JSON.stringify(folder.rules.map((rule) => rule.text)) === JSON.stringify(['full body, a longbow']), 'the folder\'s rule was replaced by set_rules')
    const session = (await test.images.list()).find((item) => item.name === 'Elf rangers')
    assert(session?.folder === folder.id && session.engine === 'sdxl', `the session sits in the folder on its engine: ${JSON.stringify(session)}`)
    const view = await scopeView(test.images, { kind: 'session', id: session.id })
    assert(view.rules.effective.some((rule) => rule.text === 'full body, a longbow' && rule.from?.id === folder.id), `the session's effective rules include the folder's: ${JSON.stringify(view.rules.effective)}`)
    assert(!view.rules.effective.some((rule) => rule.text === 'pointed ears'), 'the replaced rule no longer applies')
  } finally { await test.close() }
})

/** The sessions agent moves a session into a folder, then the folder with the session in it into another folder. */
const mover = (sessionId: () => string): Script => (body) => {
  const done = sinceRequest(body).filter((message) => message.role === 'tool').length
  if (done === 0) return toolCall('move_session', { session: sessionId(), folder: 'Elves' })
  if (done === 1) return toolCall('update_folder', { folder: 'Elves', parent: 'Fantasy' })
  return reply('Done.')
}

test('the sessions agent moves a session into a folder, and a folder with everything in it into another folder', async () => {
  let wanderer = ''
  const test = await world(mover(() => wanderer))
  try {
    wanderer = (await test.images.create({ name: 'Wanderer', engine: QWEN_ENGINE })).id
    const folder = await test.images.createFolder({ name: 'Elves' })
    const fantasy = await test.images.createFolder({ name: 'Fantasy' })
    const ranger = await test.images.create({ name: 'Elf rangers', engine: 'sdxl', folder: folder.id })
    const workspace = crypto.randomUUID()
    await test.sessions.send({ profileId: 'image-sessions', subjectId: workspace, message: 'move the wanderer into Elves and the elves into Fantasy' })
    await settled(async () => !test.sessions.busy('image-sessions', workspace))
    const sessions = await test.images.list()
    assert(sessions.find((item) => item.id === wanderer)?.folder === folder.id, `the session changed folder: ${JSON.stringify(sessions)}`)
    const library = await test.images.library()
    assert(library.folders.find((item) => item.id === folder.id)?.parent === fantasy.id, JSON.stringify(library.folders))
    const moved = sessions.find((item) => item.id === ranger.id)
    assert(moved?.folder === folder.id, `the folder's session went with it: ${JSON.stringify(moved)}`)
  } finally { await test.close() }
})

test('the sessions agent\'s State lists every image engine with its short name and the library', async () => {
  const bodies: { messages: { role: string; content: unknown }[] }[] = []
  const test = await world((body) => { bodies.push(body); return reply('Done.') })
  try {
    const workspace = crypto.randomUUID()
    await test.sessions.send({ profileId: 'image-sessions', subjectId: workspace, message: 'what do we have?' })
    await settled(async () => !test.sessions.busy('image-sessions', workspace))
    const state = JSON.stringify(bodies[0].messages)
    assert(state.includes('Qwen 2.1') && state.includes('SDXL'), `the engines are in the State: ${state.slice(0, 300)}`)
  } finally { await test.close() }
})

test('reading the live state while a request is being handed over does not mark it as left behind', async () => {
  const workspace = crypto.randomUUID()
  let reading: (() => Promise<unknown>) | null = null
  const test = await world(sessionsManager, {
    // the read lands right after the request is saved and before Conductor has it, as an event-driven refetch can
    sessionsAgent: (store) => {
      const wrapped: SessionsAgentStore = { ...store, capture: async () => wrapped, appendMessages: async (...args) => { const doc = await store.appendMessages(...args); await reading?.(); return doc } }
      return wrapped
    },
  })
  try {
    reading = () => test.sessions.get('image-sessions', workspace)
    await test.sessions.send({ profileId: 'image-sessions', subjectId: workspace, message: 'create Raced' })
    await settled(async () => !test.sessions.busy('image-sessions', workspace))
    assert((await test.images.list()).some((session) => session.name === 'Raced'), 'the request ran')
  } finally { await test.close() }
})

test('a capability token covers only its own turn, and only while the turn is outstanding', async () => {
  const test = await world(() => reply('unused'))
  try {
    const grant = test.sessions.provider.mint({ storeId: 'w-a', tabSession: null, profileId: 'image-scratchpad', subjectId: 'nope', sessionId: 'image-scratchpad:nope', turnId: 't-a', messageId: 'm-a' })
    const call = (token: string | null, turnId: string) => test.sessions.provider.handle(token, { op: 'compacted', turnId, summary: 'x', through: 'y' }).then(() => 'ok', (error) => String((error as { status?: number }).status))
    assert(await call(null, 't-a') === '401' && await call('forged', 't-a') === '401', 'unknown capabilities are refused')
    assert(await call(grant.token, 't-other') === '403', 'a capability cannot reach another turn (or its workspace)')
    assert(test.sessions.provider.outstanding('w-a', 'image-scratchpad:nope').length === 1 && test.sessions.provider.outstanding('w-test', 'image-scratchpad:nope').length === 0)
    test.sessions.provider.revokeWorkspace('w-a')
    assert(await call(grant.token, 't-a') === '401', 'a sealed workspace revokes its capabilities')
  } finally { await test.close() }
})

test('a turn runs through the AI proxy under its session, and requests sent meanwhile wait their turn', async () => {
  const test = await world(imageMaker, { delayMs: 60 })
  try {
    const session = await test.images.create({ name: 'Studio', engine: QWEN_ENGINE })
    const first = await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message: 'A lighthouse' })
    const second = await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message: 'A harbour' })
    assert(first.turn?.running && second.queued.length === 1, 'the second request waits behind the running turn')
    assert((await test.images.get(session.id))!.messages.find((message) => message.content === 'A harbour')?.status === 'queued')

    await settled(async () => !test.sessions.busy('image-scratchpad', session.id))
    const saved = (await test.images.get(session.id))!
    const requests = saved.messages.filter((message) => message.role === 'user')
    assert(requests.map((message) => message.status).join() === 'done,done', requests.map((message) => `${message.status}:${message.error}`).join())
    assert(saved.messages.filter((message) => message.role === 'assistant').length === 2, 'both turns replied')
    assert((await test.images.images(session.id)).total === 2, 'each turn made its image')
    assert(requests[0].turn!.activity[0].kind === 'generate' && requests[1].turn!.startedAt >= requests[0].turn!.finishedAt, 'in order')

    const snapshot = await test.proxy.queue()
    const ours = snapshot.requests.filter((request) => request.sessionId === `image-scratchpad:${session.id}`)
    assert(ours.length === 4 && ours.every((request) => request.state === 'done' && request.provider === 'venice' && request.turnId), 'two model calls per turn, stamped with their turn')
    assert(snapshot.sessions.find((item) => item.id === `image-scratchpad:${session.id}`)?.label === 'Image agent · Studio')
  } finally {
    await test.close()
  }
})

test('the system prompt stays the same from turn to turn (a cached prefix); session state and conversation travel with the request', async () => {
  const bodies: { messages: { role: string; content: unknown }[] }[] = []
  const test = await world((body) => { bodies.push(body); return imageMaker(body) })
  try {
    const session = await test.images.create({ name: 'Cache', engine: QWEN_ENGINE })
    for (const message of ['A fox', 'An owl']) {
      await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message })
      await settled(async () => !test.sessions.busy('image-scratchpad', session.id))
    }
    // each turn's first request: no tool result yet (later ones end with the refreshed State)
    const opening = bodies.filter((body) => !answered(body))
    const system = (body: typeof bodies[number]) => String(body.messages.find((message) => message.role === 'system')?.content ?? '')
    const user = (body: typeof bodies[number]) => JSON.stringify(body.messages.findLast((message) => message.role === 'user')?.content ?? '')
    assert(opening.length === 2 && system(opening[0]) === system(opening[1]), 'the same system prompt for both turns')
    assert(!system(opening[0]).includes('Images in the gallery') && system(opening[0]).includes('How to use your tools'), system(opening[0]).slice(0, 300))
    assert(user(opening[0]).includes('Images in the gallery: 0') && user(opening[1]).includes('Images in the gallery: 1') && user(opening[1]).includes('An owl'), user(opening[1]).slice(0, 400))
    // the second turn goes on from the first one's messages (the session is continuous): its request carries the fresh State
    // and the new request only, and the earlier request, its tool call and result are still in the conversation
    assert(!user(opening[1]).includes('A fox') && opening[1].messages.length > opening[0].messages.length + 1 && JSON.stringify(opening[1].messages).includes('A fox'), `continued: ${opening[1].messages.map((message) => message.role).join(',')}`)
  } finally {
    await test.close()
  }
})

test('stopping an admitted session cancels every waiting request', async () => {
  let release: () => void = () => {}
  const test = await world((body) => {
    if (answered(body)) return reply('Done.')
    return new Promise((done) => { release = () => done(reply('Late.')) })
  })
  try {
    const session = await test.images.create({ name: 'Stops', engine: QWEN_ENGINE })
    const sessionId = `image-scratchpad:${session.id}`
    await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message: 'Slow one' })
    await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message: 'Waiting one' })
    await settled(async () => (await test.proxy.queue()).requests.some((request) => request.sessionId === sessionId && request.state !== 'queued'))
    await test.sessions.cancel(sessionId)
    // Stop ends the model call in the proxy's queue by the request's own key, whether or not the turn's connection
    // closes: the model stays silent until the proxy has ended the call, so a late answer cannot finish it first.
    let state: string | undefined
    await settled(async () => {
      state = (await test.proxy.queue()).requests.find((request) => request.sessionId === sessionId)?.state
      return state !== 'running' && state !== 'streaming'
    })
    release()
    await settled(async () => !test.sessions.busy('image-scratchpad', session.id))
    const requests = (await test.images.get(session.id))!.messages.filter((message) => message.role === 'user')
    assert(requests[0].status === 'failed' && requests[0].error === 'Stopped before the agent finished.', `${requests[0].status} ${requests[0].error}`)
    assert(requests[1].status === 'failed' && requests[1].error === 'Cancelled before it ran.')
    assert(state === 'cancelled', `the model call was cancelled in the proxy (${state})`)
  } finally {
    release()
    await test.close()
  }
})

test('retry validation preserves failed history until its replacement can be saved', async () => {
  const test = await world(() => reply('Retried.'))
  try {
    const session = await test.images.create({ name: 'Retry history', engine: QWEN_ENGINE })
    const failed = { id: crypto.randomUUID(), role: 'user' as const, content: 'Saved request', createdAt: Date.now(), status: 'failed' as const, error: 'Original failure' }
    await test.images.appendMessages(session.id, [failed])
    const original = JSON.stringify((await test.images.get(session.id))!.messages)
    test.settings.agents['image-scratchpad'].model = ''
    let rejected = false
    try { await test.sessions.retry('image-scratchpad', session.id, failed.id) } catch { rejected = true }
    assert(rejected && JSON.stringify((await test.images.get(session.id))!.messages) === original, 'A rejected model selection must preserve the original failed record')
    test.settings.agents['image-scratchpad'].model = 'test-model'
    await test.sessions.retry('image-scratchpad', session.id, failed.id)
    await settled(async () => !test.sessions.busy('image-scratchpad', session.id))
    const saved = (await test.images.get(session.id))!.messages
    assert(!saved.some((message) => message.id === failed.id))
    const requests = saved.filter((message) => message.role === 'user')
    assert(requests.length === 1 && requests[0].content === failed.content && requests[0].status === 'done')
  } finally { await test.close() }
})

test('a turn exceeding the saved activity limit still records completion and retains every generated image', async () => {
  const policies = structuredClone(TEST_POLICIES)
  policies.agents.activityEntries = 2
  const test = await world((body) => answered(body) ? reply('Done.') : toolCall('generate', {
    prompt: 'A painted lighthouse.', label: 'Lighthouse', count: 3,
  }), { policies })
  try {
    const session = await test.images.create({ name: 'Batch history', engine: QWEN_ENGINE })
    await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message: 'Three lighthouses' })
    await settled(async () => !test.sessions.busy('image-scratchpad', session.id))
    const saved = (await test.images.get(session.id))!
    const request = saved.messages.find((message) => message.role === 'user')!
    assert(request.status === 'done' && request.turn?.phase === 'complete', `${request.status}: ${request.error}`)
    assert(request.turn.activity.length === 2 && request.turn.activity.every((activity) => activity.status === 'done'))
    assert(request.turn.activity[0].label === 'Lighthouse (2/3)' && request.turn.activity[1].label === 'Lighthouse (3/3)')
    assert((await test.images.images(session.id)).total === 3, 'the history cap does not limit image generation')
  } finally {
    await test.close()
  }
})

test('lowering policy while an accepted turn renders an image preserves the completed image and conversation', async () => {
  const policies = structuredClone(TEST_POLICIES)
  const test = await world(imageMaker, { policies, onImageRun: () => {
    policies.validation.longTextChars = 1
    policies.validation.labelChars = 1
    policies.validation.activityLabelChars = 1
    policies.storage.sessionBytes = 128
    policies.storage.metadataBytes = 128
    policies.storage.indexBytes = 128
    policies.storage.scratchImageBytes = 1
  } })
  try {
    const session = await test.images.create({ name: 'Accepted rendering', engine: QWEN_ENGINE })
    await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message: 'Paint a lighthouse' })
    await settled(async () => !test.sessions.busy('image-scratchpad', session.id))
    const saved = (await test.images.get(session.id))!
    const request = saved.messages.find((message) => message.role === 'user')!
    assert(request.status === 'done' && request.turn?.phase === 'complete', `${request.status}: ${request.error}`)
    assert(saved.messages.some((message) => message.role === 'assistant' && message.content === 'Done.'))
    const image = (await test.images.images(session.id)).images[0]
    assert(image?.status === 'complete' && (await test.images.readImage(session.id, image.id))?.length === PNG.length)
  } finally {
    await test.close()
  }
})

test('forgetting a session waits for its turn to save, so deleting its subject leaves nothing behind', async () => {
  let release: () => void = () => {}
  const test = await world((body) => {
    if (answered(body)) return reply('Done.')
    return new Promise((done) => { release = () => done(imageMaker(body) as Response) })
  })
  try {
    const session = await test.images.create({ name: 'Doomed', engine: QWEN_ENGINE })
    const sessionId = `image-scratchpad:${session.id}`
    await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message: 'Slow one' })
    await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message: 'Waiting one' })
    await settled(async () => (await test.proxy.queue()).requests.some((request) => request.sessionId === sessionId && request.state !== 'queued'))
    const forgotten = test.sessions.forget('image-scratchpad', session.id)
    release()
    await forgotten
    assert(!test.sessions.busy('image-scratchpad', session.id), 'nothing is running or waiting')
    await test.images.remove(session.id)
    await new Promise((done) => setTimeout(done, 200))
    const left = await stat(join(test.root, 'scratch', 'images', session.id)).then(() => true, () => false)
    assert(!left && !await test.images.get(session.id), 'no file of the session is written back')
  } finally {
    await test.close()
  }
})

const SUMMARY = { summary: 'Earlier we made a lighthouse.', through: null, compactedAt: 1 }
const RESET_BUSY = 'Wait for the agent to finish, or stop it, before starting a new chat.'

test('a new chat is refused while a turn runs or requests wait, then clears the conversation and summary but not the images', async () => {
  let release: () => void = () => {}
  const test = await world((body) => {
    if (answered(body)) return reply('Done.')
    return new Promise((done) => { release = () => done(imageMaker(body) as Response) })
  })
  try {
    const session = await test.images.create({ name: 'Fresh start', engine: QWEN_ENGINE })
    await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message: 'A lighthouse' })
    await test.sessions.send({ profileId: 'image-scratchpad', subjectId: session.id, message: 'A harbour' })
    for (const _ of [0, 1]) {
      try { await test.sessions.reset('image-scratchpad', session.id); throw new Error('reset was accepted') } catch (error) { assert(error instanceof Error && error.message === RESET_BUSY, String(error)) }
      if (_ === 0) await settled(async () => (await test.proxy.queue()).requests.some((request) => request.sessionId === `image-scratchpad:${session.id}` && request.state !== 'queued'))
    }
    assert((await test.images.get(session.id))!.messages.length === 2, 'a refused reset changes nothing')
    // release the first turn, then the queued one, until the session is idle
    const until = Date.now() + 20000
    while (test.sessions.busy('image-scratchpad', session.id) && Date.now() < until) { release(); await new Promise((done) => setTimeout(done, 25)) }
    assert(!test.sessions.busy('image-scratchpad', session.id))
    await test.images.setMemory(session.id, SUMMARY)
    const before = (await test.images.get(session.id))!
    assert(before.messages.length === 4 && before.currentImageId, 'two requests and two replies, with an image')
    await test.sessions.reset('image-scratchpad', session.id)
    const after = (await test.images.get(session.id))!
    assert(after.messages.length === 0 && after.memory.summary === '' && after.memory.through === null && after.memory.compactedAt === null)
    assert(after.currentImageId === before.currentImageId && after.name === before.name && after.revision === before.revision, 'the session itself stays')
    assert((await test.images.images(session.id)).total === 2, 'the images stay')
  } finally {
    await test.close()
  }
})

test('a new chat clears the sessions agent\'s conversation and summary, leaving the rest', async () => {
  const test = await world((body) => answered(body) ? reply('Done.') : /create/.test(JSON.stringify(body.messages.at(-1))) ? sessionsManager(body) : reply('Hello.'))
  try {
    const workspace = crypto.randomUUID()
    await test.sessions.send({ profileId: 'image-sessions', subjectId: workspace, message: 'create Elves' })
    await settled(async () => !test.sessions.busy('image-sessions', workspace))
    const file = join(test.root, `scratch/image-sessions/${workspace}/conversation.json`)
    assert(JSON.parse(await readFile(file, 'utf8')).messages.length === 2)
    await test.sessions.reset('image-sessions', workspace)
    const conversation = JSON.parse(await readFile(file, 'utf8'))
    assert(conversation.messages.length === 0 && conversation.memory.summary === '')
    assert((await test.images.list()).some((session) => session.name === 'Elves'), 'the sessions the agent made stay')
  } finally {
    await test.close()
  }
})

test('sessions on a one-at-a-time provider never overlap; parallel providers do', async () => {
  for (const provider of ['custom-local', 'venice'] as const) {
    const test = await world(imageMaker, { provider, delayMs: 150 })
    try {
      const a = await test.images.create({ name: 'A', engine: QWEN_ENGINE })
      const b = await test.images.create({ name: 'B', engine: QWEN_ENGINE })
      await test.sessions.send({ profileId: 'image-scratchpad', subjectId: a.id, message: 'One' })
      await test.sessions.send({ profileId: 'image-scratchpad', subjectId: b.id, message: 'Two' })
      await settled(async () => !test.sessions.busy('image-scratchpad', a.id) && !test.sessions.busy('image-scratchpad', b.id))
      assert((await test.images.images(null)).total === 2)
      if (provider === 'custom-local') assert(test.peak() === 1, `Serial lane saw ${test.peak()} requests at once`)
      else assert(test.peak() === 2, `the parallel lane ran ${test.peak()} at once`)
    } finally {
      await test.close()
    }
  }
})

test('delegate waits for another agent\'s reply, labels the request with its sender, and report reads it back', async () => {
  const test = await world((body) => answered(body) ? reply('Created it.') : sessionsManager(body), { delayMs: 40 })
  try {
    const workspace = crypto.randomUUID()
    const done = await test.sessions.delegate({ profileId: 'image-sessions', subjectId: workspace, message: 'create Delegated', from: 'video-scripts', waitMs: 15_000 })
    assert(done.status === 'done' && done.reply === 'Created it.' && done.turnId && done.messageId, JSON.stringify(done))
    assert((await test.images.list()).some((session) => session.name === 'Delegated'))
    const conversation = JSON.parse(await readFile(join(test.root, `scratch/image-sessions/${workspace}/conversation.json`), 'utf8'))
    assert(conversation.messages[0].from === 'video-scripts', 'the request names its sender')
    const again = await test.sessions.report({ profileId: 'image-sessions', subjectId: workspace, messageId: done.messageId })
    assert(again.status === 'done' && again.reply === 'Created it.', JSON.stringify(again))
  } finally { await test.close() }
})

test('delegate answers "working" after waitMs, queues behind a running turn, and an aborted signal stops the request', async () => {
  const test = await world((body) => answered(body) ? reply('Ok.') : sessionsManager(body), { delayMs: 300 })
  try {
    const workspace = crypto.randomUUID()
    const slow = await test.sessions.delegate({ profileId: 'image-sessions', subjectId: workspace, message: 'create Slow', from: 'video-scripts', waitMs: 20 })
    assert(slow.status === 'working' && slow.reply === null, JSON.stringify(slow))
    const waiting = await test.sessions.delegate({ profileId: 'image-sessions', subjectId: workspace, message: 'create Next', from: 'video-scripts', waitMs: 20 })
    assert(waiting.status === 'queued', JSON.stringify(waiting))
    const controller = new AbortController()
    const pending = test.sessions.delegate({ profileId: 'image-sessions', subjectId: workspace, message: 'create Aborted', from: 'video-scripts', waitMs: 15_000, signal: controller.signal })
    setTimeout(() => controller.abort(), 50)
    const aborted = await pending
    assert(aborted.status === 'failed', JSON.stringify(aborted))
    await settled(async () => !test.sessions.busy('image-sessions', workspace))
    const finished = await test.sessions.report({ profileId: 'image-sessions', subjectId: workspace, messageId: slow.messageId })
    assert(finished.status === 'done' && finished.reply === 'Ok.', JSON.stringify(finished))
    const names = (await test.images.list()).map((session) => session.name)
    assert(names.includes('Slow') && names.includes('Next') && !names.includes('Aborted'), names.join())
  } finally { await test.close() }
})

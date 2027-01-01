import { test } from 'bun:test'
import { createServer as createTcpServer, type Socket } from 'node:net'
import { createTestHub } from '../backplane/testing.ts'
import { decodeEvent, encodeJson, eventSubject, isConfigKeySafe, parseEventPayload, parseEventSubject, TOPICS, workspaceConfigKey, workspaceOfConfigKey } from '../backplane/contract.ts'
import { subjectMatches } from '../backplane/transport.ts'
import { createEventHub, createHubWebSocket, type HubSocketData } from '../backplane/hub.ts'

/** The shared backplane contract: subjects, topics, payload checks and KV keys both services rely on. */
function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('subjects carry the scope as one token and round-trip; anything outside the contract is refused', () => {
  assert(eventSubject('workspace:abc', 'queue.changed') === 'aistudio.workspace:abc.queue.changed')
  const parsed = parseEventSubject(eventSubject('session:s-1', 'session.attached'))!
  assert(parsed.scope === 'session:s-1' && parsed.topic === 'session.attached')
  assert(parseEventSubject('aistudio.workspace:abc.not.a.topic') === null, 'unknown topic')
  assert(parseEventSubject('aistudio.job:abc.job.state') === null, 'unknown scope kind')
  assert(parseEventSubject('other.global.resync') === null)
  assert(subjectMatches('workspace.*.conductor', 'workspace.x.conductor') && !subjectMatches('workspace.*.conductor', 'global.conductor'))
})

test('every topic has one publisher and payloads are checked on receipt', () => {
  assert(Object.values(TOPICS).every((owner) => owner === 'app' || owner === 'conductor'))
  assert(parseEventPayload('settings.changed', { ids: ['app/ui'] }))
  assert(parseEventPayload('settings.changed', { ids: 'app/ui' }) === null)
  assert(parseEventPayload('job.state', { jobId: 'j', lane: 'comfyui', state: 'running', progress: null, error: null }))
  assert(parseEventPayload('job.state', { jobId: 'j' }) === null)
  assert(parseEventPayload('agent.turn', { sessionId: 's', turn: null, queued: [] }))
  assert(parseEventPayload('agent.turn', { sessionId: 's', turn: { id: 't' }, queued: [] }) === null, 'a turn needs its running flag and activity')
  const good = decodeEvent(eventSubject('global', 'setup.state'), encodeJson({ at: 5, payload: { complete: true, ready: false, revision: 'r' } }), 9)
  assert(good?.topic === 'setup.state' && good.seq === 9 && good.at === 5 && good.payload.ready === false)
  assert(decodeEvent(eventSubject('global', 'setup.state'), encodeJson({ at: 5, payload: { ready: 'yes' } }), 10) === null)
  assert(decodeEvent(eventSubject('global', 'setup.state'), new TextEncoder().encode('{not json'), 11) === null)
})

test('live previews are jpeg or png frames on the workspace scope, and carry their data', () => {
  assert(TOPICS['job.preview'] === 'conductor' && TOPICS['run.preview'] === 'app')
  assert(parseEventPayload('job.preview', { jobId: 'j', lane: 'comfyui', at: 5, mime: 'image/jpeg', data: 'AAAA' }))
  assert(parseEventPayload('job.preview', { jobId: 'j', lane: 'comfyui', at: 5, mime: 'image/gif', data: 'AAAA' }) === null, 'a preview is a jpeg or png')
  assert(parseEventPayload('job.preview', { jobId: 'j', lane: 'comfyui', mime: 'image/png', data: 'AAAA' }) === null, 'a preview has its time')
  assert(parseEventPayload('run.preview', { ownerId: 'item', jobId: 'j', at: 5, mime: 'image/png', data: 'AAAA' }))
  assert(parseEventPayload('run.preview', { ownerId: 'item', jobId: 'j', at: 5, mime: 'image/png' }) === null, 'a preview carries its data')
  const frame = decodeEvent(eventSubject('workspace:w-1', 'job.preview'), encodeJson({ at: 5, payload: { jobId: 'j', lane: 'comfyui', at: 5, mime: 'image/png', data: 'AAAA' } }), 4)
  assert(frame?.scope === 'workspace:w-1' && frame.topic === 'job.preview' && frame.seq === 4, 'a dotted topic round-trips on its workspace scope')
})

test('config keys name a workspace only when its id is key-safe', () => {
  assert(workspaceOfConfigKey(workspaceConfigKey('abc-1')) === 'abc-1')
  assert(workspaceOfConfigKey('global.conductor') === null)
  assert(isConfigKeySafe('abc-1') && !isConfigKeySafe('a.b'))
})

test('the hub is fire and forget: a subscriber gets what is published while it listens, nothing before or after', async () => {
  const { hub, client: connect } = createTestHub()
  const client = connect()
  await client.publish('aistudio.global.resync', encodeJson({}))
  const seen: number[] = []
  const stop = client.follow(0, (message) => seen.push(message.seq))
  const first = await client.publish('aistudio.global.resync', encodeJson({}))
  const second = await client.publish('aistudio.global.resync', encodeJson({}))
  stop()
  await client.publish('aistudio.global.resync', encodeJson({}))
  assert(JSON.stringify(seen) === JSON.stringify([first, second]) && second === first + 1, `only what was published while it listened, in order: ${seen}`)
  const info = await client.streamInfo()
  assert(info.first === info.last + 1, 'nothing can be read back')
  const keys: string[] = []
  client.kvWatch('workspace.*.conductor', (change) => keys.push(`${change.key}:${change.value ? 'put' : 'delete'}`))
  await client.kvPut('workspace.a.conductor', encodeJson({}))
  await client.kvDelete('workspace.a.conductor')
  assert(JSON.stringify(keys) === JSON.stringify(['workspace.a.conductor:put', 'workspace.a.conductor:delete']) && hub.state.size === 0, 'config keys hold current values only')
  hub.setConnected(false)
  assert(!client.connected())
})

test('the app\'s socket reaches the hub: token first, then publish, subscribe and config keys; reconnects renew subscriptions', async () => {
  const { createSocketTransport } = await import('../backplane/socket.ts')
  const hub = createEventHub()
  const peers: number[] = []
  hub.onPeer(() => peers.push(Date.now()))
  const startHub = (port: number) => Bun.serve<HubSocketData>({
    port,
    hostname: '127.0.0.1',
    fetch(request, server) {
      if (server.upgrade(request, { data: { hub, token: 'secret' } })) return undefined
      return new Response('upgrade required', { status: 426 })
    },
    websocket: createHubWebSocket(),
  })
  let server = startHub(0)
  const port = server.port!
  const refused = createSocketTransport({ target: async () => ({ url: `ws://127.0.0.1:${port}`, token: 'wrong' }), retryMs: 50 })
  const app = createSocketTransport({ target: async () => ({ url: `ws://127.0.0.1:${port}`, token: 'secret' }), retryMs: 50 })
  try {
    const until = async (check: () => boolean) => { for (let i = 0; i < 200 && !check(); i++) await new Promise((resolve) => setTimeout(resolve, 10)) }
    const seen: string[] = []
    app.listen('aistudio.global.>', (message) => seen.push(new TextDecoder().decode(message.data)))
    await until(() => app.connected() && peers.length > 0)
    assert(app.connected() && !refused.connected() && peers.length === 1, 'a wrong token never connects; the right one is announced once it has subscribed')
    await hub.client().publish('aistudio.global.resync', encodeJson({ from: 'conductor' }))
    await app.publish('aistudio.global.settings.changed', encodeJson({ from: 'app' }))
    await until(() => seen.length === 2)
    assert(seen.join() === '{"from":"conductor"},{"from":"app"}', seen.join())
    await app.kvPut('workspace.w1.conductor', encodeJson({ revision: 'r' }))
    assert(hub.state.has('workspace.w1.conductor'))
    await server.stop(true)
    await until(() => !app.connected())
    assert(!app.connected())
    await hub.client().publish('aistudio.global.resync', encodeJson({ from: 'nobody listening' }))
    server = startHub(port)
    await until(() => app.connected() && peers.length === 2)
    await hub.client().publish('aistudio.global.resync', encodeJson({ from: 'after' }))
    await until(() => seen.length === 3)
    assert(seen.at(-1) === '{"from":"after"}' && !seen.some((item) => item.includes('nobody')), 'an event nobody heard is gone; the renewed subscription gets new ones')
  } finally {
    await app.close()
    await refused.close()
    await server.stop(true).catch(() => {})
  }
})

test('a handshake that never answers is given up and retried, and a connection that goes silent is replaced', async () => {
  const { createSocketTransport } = await import('../backplane/socket.ts')
  const until = async (check: () => boolean) => { for (let i = 0; i < 300 && !check(); i++) await new Promise((resolve) => setTimeout(resolve, 10)) }
  // a gateway holding the request while the service restarts: the connection is accepted and nothing ever answers
  const held: Socket[] = []
  const silent = createTcpServer((conn) => { held.push(conn) })
  await new Promise<void>((resolve) => silent.listen(0, '127.0.0.1', resolve))
  const silentPort = (silent.address() as { port: number }).port
  // a hub that answers the token and then nothing else, as a connection whose peer vanished without closing
  let ready = 0
  const mute = Bun.serve({
    port: 0,
    hostname: '127.0.0.1',
    fetch(request, server) {
      if (server.upgrade(request)) return undefined
      return new Response('upgrade required', { status: 426 })
    },
    websocket: {
      message(ws, data) {
        if (JSON.parse(String(data)).t === 'auth') {
          ready += 1
          ws.send(JSON.stringify({ t: 'ready' }))
        }
      },
    },
  })
  let attempts = 0
  const urls = [`ws://127.0.0.1:${silentPort}`, `ws://127.0.0.1:${mute.port}`]
  const transitions: boolean[] = []
  const app = createSocketTransport({ target: async () => ({ url: urls[Math.min(attempts++, 1)], token: 't' }), retryMs: 20, connectMs: 100, requestMs: 50, heartbeatMs: 60 })
  app.onStatus((connected) => transitions.push(connected))
  try {
    await until(() => transitions.filter(Boolean).length >= 2)
    assert(attempts >= 2 && held.length >= 1, 'the held handshake was given up and another attempt made')
    assert(transitions.join().startsWith('true,false,true') && ready >= 2, `the silent connection was replaced: ${transitions.join()}`)
  } finally {
    await app.close()
    for (const conn of held) { try { conn.destroy() } catch { /* closed */ } }
    silent.close()
    await mute.stop(true)
  }
})

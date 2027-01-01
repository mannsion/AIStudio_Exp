import { lstat, mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { createAgentHost } from './agents/host.ts'
import { createTurnHost } from './agents/turns.ts'
import { createConfigStore } from './config.ts'
import { createHandler } from './handler.ts'
import { createQueue } from './queue.ts'
import { resolveProviderPlugin } from './providers/index.ts'
import { setEngineRuntime } from './jobs/engine.ts'
import { createJobStore } from './jobs/store.ts'
import { lockConfiguredRuntime } from './lifecycle/lock.ts'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createRuntimeControl } from './control/runtime.ts'
import { readStartupBootstrap, readStartupNetwork, serviceEndpoint } from './control/configuration.ts'
import type { ControlPlane, ControlStatus } from './control/types.ts'
import { COMFY_WORKERS, type ComfyWorker } from '../contracts/jobs.ts'
import { eventPublisher, liveContexts, startConductorEvents } from './events/mod.ts'
import { createEventHub, createHubWebSocket, type EventHub, type HubSocketData } from '../backplane/hub.ts'

/**
 * The AI proxy's entry point: token file, config store, queue, proxy-side
 * agents (server/agents/: their model calls come back through this server's
 * own routes, so `selfUrl` is where it listens) and the HTTP handler.
 */

async function exists(path: string): Promise<boolean> {
  try {
    await lstat(path)
    return true
  } catch (error) {
    if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') return false
    throw error
  }
}

function base64Url(bytes: Uint8Array): string {
  const base64 = btoa(String.fromCharCode(...bytes))
  return base64.replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

/** Temp file plus rename, so a crash mid-write never leaves a truncated token file. */
async function writeAtomic(path: string, text: string, mode: number) {
  const temporary = `${path}.${crypto.randomUUID()}.tmp`
  await writeFile(temporary, text, { encoding: 'utf8', mode })
  await rename(temporary, path)
}

/** Created once on first start; a restart reuses the same token. */
async function ensureToken(dataDir: string): Promise<string> {
  const path = `${dataDir}/api.token`
  if (!(await exists(path))) {
    const bytes = crypto.getRandomValues(new Uint8Array(32))
    await writeAtomic(path, `${base64Url(bytes)}\n`, 0o600)
  }
  return (await readFile(path, 'utf8')).trim()
}

/**
 * `events`: the event hub (backplane/hub.ts), the one place events pass through. Conductor publishes service/setup/GPU/job
 * and agent-turn events and keeps the app's live workspace contexts through its in-process client; the app connects to it
 * at `/events/socket` (a WebSocket that proves Conductor's token in its first message).
 */
export async function createServer(dataDir: string, selfUrl: () => string, control?: ControlPlane, root?: string, events?: { hub: EventHub }) {
  await mkdir(dataDir, { recursive: true, mode: 0o700 })
  const token = await ensureToken(dataDir)
  const config = createConfigStore()
  const queue = createQueue({ config })
  const jobs = createJobStore({ plugins: queue.plugins, lanes: queue.lanes })
  const agents = createAgentHost({ selfUrl, token, config: () => config.get() })
  // The app's tool provider, reached through the gateway like its setup repository.
  const appUrl = root ? `${(await readStartupNetwork(root, await readStartupBootstrap(root))).gateway}/api/internal/agents` : null
  const turns = createTurnHost({
    selfUrl, token, cancelRequest: (key) => { queue.cancelKey(key) }, config: () => config.get(), agentPlugins: () => queue.plugins.host.agents(), runAgent: (name, request, signal) => agents.run(name, request, signal),
    thinkingCapField: (provider) => { try { return resolveProviderPlugin(provider, queue.plugins.host).capabilities.thinkingCapField ?? null } catch { return null } },
    liveStatus: async (provider, model, signal) => {
      let plugin
      try { plugin = resolveProviderPlugin(provider, queue.plugins.host) } catch { return null }
      return plugin.live ? await plugin.live({ baseUrl: provider.baseUrl, apiKey: provider.apiKey, model, signal }) : null
    },
    jobs, publisher: eventPublisher, contexts: liveContexts, appUrl: () => appUrl,
  })
  const runtime = root ? await createRuntimeControl(root, token, () => lockConfiguredRuntime(config, queue, agents)) : null
  // Every read of the control status also tells the ComfyUI pool which workers are on, where they are and whether they are
  // healthy; the event observer reads it at once and on every runtime change, so the pool never polls.
  const bootstrap = root ? await readStartupBootstrap(root) : null
  const comfyWorkers = (status: ControlStatus, connections: Record<string, { device?: { kind: string; id?: string } | null }> | null) => status.services
    .filter((service) => (COMFY_WORKERS as readonly string[]).includes(service.id) && service.mode === 'local')
    .map((service) => ({ id: service.id as ComfyWorker, url: serviceEndpoint(bootstrap!, service.id, status.network.gateway), up: service.state === 'healthy', card: connections?.[service.id]?.device?.id ?? null }))
  if (runtime) setEngineRuntime(runtime.engines)
  /** The GPUs for engine jobs, by name: the highest RTX number is the fast one. */
  const engineCards = async () => {
    const inventory = await runtime!.gpus().catch(() => null)
    if (inventory?.state !== 'ready') return
    const number = (name: string) => Number(/(\d{4})/.exec(name)?.[1] ?? 0)
    const best = Math.max(...inventory.devices.map((device) => number(device.name)))
    let taken = false
    jobs.cards(inventory.devices.map((device) => {
      const fast = !taken && number(device.name) === best
      if (fast) taken = true
      return { id: device.id, name: device.name, fast }
    }))
  }
  const runtimeControl: ControlPlane | undefined = runtime
    ? { ...runtime.control, status: async () => { const [status, connections] = await Promise.all([runtime.control.status(), runtime.connections(), engineCards()]); jobs.workers(comfyWorkers(status, connections)); return status } }
    : undefined
  const published = events && runtime ? startConductorEvents({ transport: events.hub.client(), onPeer: events.hub.onPeer, jobs, queue, changes: runtime.changes, control: runtimeControl, setup: runtime.setup }) : null
  const setup = published?.setup ?? runtime?.setup
  const handle = createHandler({ token, config, queue, agents, jobs, turns, control: runtimeControl ?? control, setup, authorize: runtime?.authorize, shutdown: runtime?.shutdown, disk: runtime?.disk })
  const handler = (request: Request, server?: Bun.Server<HubSocketData>): Promise<Response> | Response | undefined => {
    if (events && server && new URL(request.url).pathname === '/events/socket' && request.headers.get('upgrade')?.toLowerCase() === 'websocket') {
      if (server.upgrade(request, { data: { hub: events.hub, token } })) return undefined
      return new Response('WebSocket upgrade failed.', { status: 400 })
    }
    return handle(request)
  }
  return { token, config, queue, jobs, agents, turns, handler, websocket: createHubWebSocket() }
}

if (import.meta.main) {
  const root = process.env.AISTUDIO_STACK_ROOT ?? resolve(dirname(fileURLToPath(import.meta.url)), '../../..')
  const bootstrap = await readStartupBootstrap(root)
  const dataDir = process.env.CONDUCTOR_DATA ?? join(root, 'infrastructure', 'conductor', 'data')
  const port = Number(process.env.CONDUCTOR_PORT ?? bootstrap.conductor.port)
  const hostname = process.env.CONDUCTOR_BIND ?? bootstrap.conductor.host
  if (!['0.0.0.0', '127.0.0.1', 'localhost', '::1'].includes(hostname)) throw new Error('Conductor requires a valid container bind address.')
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Conductor requires a valid port.')
  const self = hostname === '0.0.0.0' ? '127.0.0.1' : hostname.includes(':') ? `[${hostname}]` : hostname
  const { handler, websocket } = await createServer(dataDir, () => `http://${self}:${port}`, undefined, root, { hub: createEventHub() })
  console.log(`[conductor] ready on :${port}`)
  Bun.serve<HubSocketData>({ port, hostname, idleTimeout: 0, fetch: handler, websocket })
}

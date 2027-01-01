import { mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import type { Plugin } from 'vite'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'

const execute = promisify(execFile)

export async function verifyDevelopmentGateway(options: { bind: string; port: number; project: string; gatewayService: string; dockerTimeoutMs: number; healthTimeoutMs: number; outputBytes: number }, run: (args: string[], timeout: number) => Promise<string> = async (args, timeout) => (await execute('docker', args, { timeout, maxBuffer: options.outputBytes })).stdout) {
  const found = (await run(['ps', '--filter', `label=com.docker.compose.project=${options.project}`, '--filter', `label=com.docker.compose.service=${options.gatewayService}`, '--format', '{{.ID}}'], options.dockerTimeoutMs)).trim().split(/\s+/).filter(Boolean)
  if (found.length !== 1) throw new Error('The project Traefik container is not running. Run docker compose up from the project root, then retry bun run dev.')
  const host = /^(127\.|localhost$|\[?::1\]?$)/.test(options.bind) ? 'host.docker.internal' : options.bind
  const target = `http://${host}:${options.port}/health`
  try {
    const output = await run(['exec', found[0], 'wget', '-q', '-T', String(Math.max(1, Math.ceil(options.healthTimeoutMs / 1000))), '-O', '-', target], options.dockerTimeoutMs)
    if (JSON.parse(output).ok !== true) throw new Error('Health check failed')
  } catch {
    throw new Error(`Traefik cannot reach local Vite at ${target}. The host must permit inbound TCP on this private development interface from the project Docker bridge. Check the host firewall or Docker Desktop host connectivity. No development route was installed; no firewall settings were changed.`)
  }
}

/** Host names other computers use for this machine (`AISTUDIO_LAN_HOSTS` in the gateway's local.env, space or comma separated). */
export function lanHostsFromEnv(envText: string): string[] {
  const line = envText.split('\n').find((item) => /^\s*AISTUDIO_LAN_HOSTS\s*=/.test(item))
  return (line?.split('=')[1] ?? '').replace(/["']/g, '').split(/[\s,]+/).map((host) => host.trim().toLowerCase()).filter(Boolean)
}

/** `lanHosts`: host names that also reach the gateway from the LAN (Vite answers raw IP addresses by itself). */
export function developmentServerOptions(bind: string, gateway: string, port: number, internalGateway: string, lanHosts: readonly string[] = []) {
  if (!bind || ['0.0.0.0', '::', '[::]'].includes(bind)) throw new Error('Development requires a loopback or discovered Docker bridge bind address. Use bun run dev.')
  const url = new URL(gateway)
  if (!['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname) || url.protocol !== 'http:') throw new Error('Development requires the local Traefik gateway.')
  // HMR's socket goes to the host the page came from (this machine or its LAN address, AISTUDIO_LAN_ADDRESS) on the gateway's port
  return { host: bind, port, strictPort: true, allowedHosts: [url.hostname, internalGateway, ...lanHosts], hmr: { protocol: 'ws' as const, clientPort: Number(url.port || 80) } }
}

/** A route belongs to one Vite instance; an older instance cannot remove its replacement. */
export function installDevelopmentRoute(directory: string, port: number, owner: string, bind = '127.0.0.1') {
  const path = join(directory, 'aistudio-development.yaml')
  const lease = join(directory, 'aistudio-development.lease')
  const host = /^(127\.|localhost$|\[?::1\]?$)/.test(bind) ? 'host.docker.internal' : bind
  const text = `# AIStudio development ${owner}\n${JSON.stringify({ http: {
    routers: { 'aistudio-development': { entryPoints: ['web'], rule: 'PathPrefix(`/`)', priority: 2, service: 'aistudio-development' } },
    services: { 'aistudio-development': { loadBalancer: { servers: [{ url: `http://${host}:${port}` }] } } },
  } }, null, 2)}\n`
  mkdirSync(directory, { recursive: true })
  const temporary = `${path}.${owner}.tmp`
  writeFileSync(temporary, text)
  writeFileSync(lease, JSON.stringify({ owner, pid: process.pid, startedAt: Date.now() - process.uptime() * 1000 }))
  renameSync(temporary, path)
  return () => {
    try {
      if (readFileSync(path, 'utf8') === text) {
        unlinkSync(path)
        if (JSON.parse(readFileSync(lease, 'utf8')).owner === owner) unlinkSync(lease)
      }
    }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error }
  }
}

export function developmentGateway(options: { directory: string; port: number; gateway: string; owner: string; bind: string; project: string; gatewayService: string; dockerTimeoutMs: number; healthTimeoutMs: number; requestTimeoutMs: number; outputBytes: number }): Plugin {
  return {
    name: 'aistudio-development-gateway',
    apply: 'serve',
    configureServer(server) {
      let remove = () => {}
      let ready = false
      let closed = false
      const cleanup = () => { remove(); remove = () => {} }
      server.httpServer?.once('listening', () => {
        void (async () => {
          const local = await fetch(`http://${options.bind}:${options.port}/health`, { signal: AbortSignal.timeout(options.requestTimeoutMs) })
          if (!local.ok || (await local.json()).ok !== true) throw new Error('Local Vite did not pass its health check. Review its startup errors before retrying.')
          await verifyDevelopmentGateway(options)
          if (closed) return
          remove = installDevelopmentRoute(options.directory, options.port, options.owner, options.bind)
          ready = true
          server.printUrls()
        })().catch((error) => { if (closed) return; server.config.logger.error(error instanceof Error ? error.message : 'Development gateway verification failed.'); cleanup(); void server.close().finally(() => process.exit(1)) })
      })
      process.once('exit', cleanup)
      const stop = () => { cleanup(); void server.close().finally(() => process.exit()) }
      process.once('SIGINT', stop)
      process.once('SIGTERM', stop)
      server.httpServer?.once('close', () => {
        closed = true
        cleanup()
        process.off('exit', cleanup)
        process.off('SIGINT', stop)
        process.off('SIGTERM', stop)
      })
      server.printUrls = () => server.config.logger.info(ready ? `  ➜  Local:   ${options.gateway.replace(/\/$/, '')}/` : '  Checking local Vite and private Traefik connectivity…')
    },
  }
}

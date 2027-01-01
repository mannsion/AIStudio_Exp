import { existsSync, readFileSync, rmSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  clearDevelopmentRoute,
  discoverDevBindHost,
  getBootstrapConfig,
  getGatewayUrl,
  invokeCompose,
  stackRoot,
  stopReleaseInterface,
} from '../../../infrastructure/conductor/scripts/bootstrap.ts'

const appRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')

clearDevelopmentRoute()
stopReleaseInterface()
invokeCompose(['stop', 'app'])

const config = getBootstrapConfig()
const bind = discoverDevBindHost()
const session = crypto.randomUUID().replaceAll('-', '')
const routeDir = join(stackRoot, 'infrastructure/configuration/services/traefik/dynamic')
const route = join(routeDir, 'aistudio-development.yaml')
const lease = join(routeDir, 'aistudio-development.lease')

const env: Record<string, string> = {
  ...Object.fromEntries(Object.entries(process.env).filter((kv): kv is [string, string] => kv[1] !== undefined)),
  AISTUDIO_DEV_BIND_HOST: bind,
  AISTUDIO_APP_PORT: String(config.app.port),
  AISTUDIO_GATEWAY_URL: getGatewayUrl(),
  AISTUDIO_DEV_SESSION: session,
  AISTUDIO_DEV_PROJECT: config.docker.project,
  AISTUDIO_DEV_ROUTE_DIRECTORY: routeDir,
}

function cleanup() {
  if (existsSync(route) && readFileSync(route, 'utf8').split(/\r?\n/)[0] === `# AIStudio development ${session}`) {
    rmSync(route, { force: true })
    rmSync(lease, { force: true })
  }
}

let child: ReturnType<typeof Bun.spawn> | null = null
for (const sig of ['SIGINT', 'SIGTERM'] as const) {
  process.on(sig, () => {
    try { child?.kill(sig) } catch { /* exited */ }
    cleanup()
    process.exit(0)
  })
}

try {
  let restarts = 0
  while (true) {
    child = Bun.spawn(['bunx', 'vite'], { cwd: appRoot, env, stdin: 'inherit', stdout: 'inherit', stderr: 'inherit' })
    const code = await child.exited
    child = null
    if (code === 0) break
    if ([130, 143, 137].includes(code) || restarts >= 20) {
      throw new Error(`The local Vite development server stopped with exit code ${code}.`)
    }
    restarts++
    console.log(`The local Vite development server stopped (exit code ${code}); starting it again (${restarts} of 20).`)
  }
} finally {
  cleanup()
}

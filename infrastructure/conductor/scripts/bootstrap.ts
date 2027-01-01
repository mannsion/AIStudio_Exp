import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { networkInterfaces } from 'node:os'
import { homeFromLocalEnv, resolveHome } from '../../weightroom/packages/server/src/access.ts'

export const stackRoot = process.env.AISTUDIO_STACK_ROOT
  ? resolve(process.env.AISTUDIO_STACK_ROOT)
  : resolve(dirname(fileURLToPath(import.meta.url)), '../../..')

export type StartupConfig = {
  version: number
  app: { host: string; port: number }
  gateway: { host: string; port: number; publicHost: string }
  docker: { project: string; socket: string; identityProbeImage: string }
  timings: { pollMs: number; healthTimeoutMs: number; commandTimeoutMs: number }
  groups: { bootstrap: string[]; development: string[] }
  services: { id: string }[]
}

export function getBootstrapConfig(): StartupConfig {
  const path = join(stackRoot, 'infrastructure/configuration/bootstrap/startup.json')
  const config = JSON.parse(readFileSync(path, 'utf8')) as StartupConfig
  if (config.version !== 1 || !config.groups.bootstrap.length || !config.groups.development.length) {
    throw new Error('The startup service catalog is invalid.')
  }
  return config
}

function readEnvValue(file: string, name: string): string {
  if (!existsSync(file)) return ''
  const re = new RegExp(`^\\s*${name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*=`)
  for (const line of readFileSync(file, 'utf8').split(/\r?\n/)) {
    if (!re.test(line)) continue
    const val = line.slice(line.indexOf('=') + 1).trim()
    if (val.length >= 2 && val.startsWith("'") && val.endsWith("'")) return val.slice(1, -1).replaceAll("\\'", "'")
    return val.replace(/^"|"$/g, '')
  }
  return ''
}

function probeDockerSocketGid(config: StartupConfig): string {
  const probe = 'const { stat } = await import("node:fs/promises"); const s = await stat("/socket"); if (s.gid === null || (s.mode & 61440) !== 49152) throw new Error("Not a Unix socket"); console.log(JSON.stringify({gid:s.gid}));'
  const proc = Bun.spawnSync([
    'docker', 'run', '--rm', '--network', 'none', '--read-only',
    '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true',
    '--user', '65534:65534',
    '--mount', `type=bind,source=${config.docker.socket},target=/socket,readonly`,
    config.docker.identityProbeImage,
    'bun', '-e', probe,
  ], { stdout: 'pipe', stderr: 'pipe' })
  const out = proc.stdout.toString('utf8').trim()
  const match = /^\{"gid":(\d+)\}$/m.exec(out)
  if (proc.exitCode !== 0 || !match) {
    throw new Error(`Docker socket identity could not be verified: ${proc.stderr.toString('utf8').trim() || out}`)
  }
  return match[1]
}

export function initializeConfiguration(): void {
  const servicesRoot = join(stackRoot, 'infrastructure/configuration/services')
  for (const entry of readdirSync(servicesRoot, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue
    const example = join(servicesRoot, entry.name, 'local.env.example')
    const target = join(servicesRoot, entry.name, 'local.env')
    if (existsSync(example) && !existsSync(target)) copyFileSync(example, target)
  }

  const wrLocal = './infrastructure/weightroom/configuration/local.env'
  const wrEnv = existsSync(join(stackRoot, wrLocal)) ? wrLocal : `${wrLocal}.example`
  process.env.AISTUDIO_WEIGHTROOM_ENV = wrEnv

  const bootstrapDir = join(stackRoot, 'infrastructure/configuration/bootstrap')
  const bootstrapFile = join(bootstrapDir, 'local.env')
  const bootstrapExample = join(bootstrapDir, 'local.env.example')

  if (!process.env.WEIGHTROOM_HOME) {
    process.env.WEIGHTROOM_HOME = readEnvValue(bootstrapFile, 'WEIGHTROOM_HOME')
    process.env.AISTUDIO_WEIGHTROOM_HOME_SOURCE = readEnvValue(bootstrapFile, 'AISTUDIO_WEIGHTROOM_HOME_SOURCE')
  }

  const wrText = existsSync(join(stackRoot, wrEnv)) ? readFileSync(join(stackRoot, wrEnv), 'utf8') : ''
  const override = process.env.WEIGHTROOM_HOME || homeFromLocalEnv(wrText)
  const prior = process.env.AISTUDIO_WEIGHTROOM_HOME_SOURCE
  const os = process.platform === 'win32' ? 'windows' : process.platform
  const home = resolveHome({ override, env: process.env, os })
  const source = override ? (prior === 'cache' ? 'cache' : 'configured') : 'cache'

  process.env.WEIGHTROOM_HOME = home
  process.env.AISTUDIO_NATIVE_WEIGHTROOM_HOME = home
  process.env.AISTUDIO_NATIVE_STACK_ROOT = stackRoot
  process.env.AISTUDIO_WEIGHTROOM_HOME_SOURCE = source
  mkdirSync(home, { recursive: true })

  const config = getBootstrapConfig()
  const values: Record<string, string> = {}
  const defaultUid = process.getuid?.() ? String(process.getuid()) : '1000'
  const defaultGid = process.getgid?.() ? String(process.getgid()) : '1000'

  for (const [key, fallback] of [['AISTUDIO_UID', defaultUid], ['AISTUDIO_GID', defaultGid]] as const) {
    const val = process.env[key] || readEnvValue(bootstrapFile, key) || readEnvValue(bootstrapExample, key) || fallback
    const num = Number(val)
    if (!Number.isInteger(num) || num < 0 || (key === 'AISTUDIO_UID' && num === 0)) {
      throw new Error(`Configure a valid non-root service identity in ${bootstrapFile} (${key}).`)
    }
    values[key] = String(num)
  }

  const actualGroup = probeDockerSocketGid(config)
  const configuredGroup = process.env.AISTUDIO_DOCKER_GID || readEnvValue(bootstrapFile, 'AISTUDIO_DOCKER_GID')
  if (configuredGroup && configuredGroup !== actualGroup) {
    throw new Error(`AISTUDIO_DOCKER_GID does not match the Docker daemon socket. Set it to ${actualGroup} in ${bootstrapFile}, then retry.`)
  }
  values.AISTUDIO_DOCKER_GID = actualGroup

  for (const name of ['WEIGHTROOM_HOME', 'AISTUDIO_WEIGHTROOM_ENV', 'AISTUDIO_NATIVE_WEIGHTROOM_HOME', 'AISTUDIO_NATIVE_STACK_ROOT', 'AISTUDIO_WEIGHTROOM_HOME_SOURCE']) {
    if (process.env[name]) values[name] = process.env[name]!
  }

  const fileExists = existsSync(bootstrapFile)
  let content = readFileSync(fileExists ? bootstrapFile : bootstrapExample, 'utf8')
  const numericKeys = new Set(['AISTUDIO_UID', 'AISTUDIO_GID', 'AISTUDIO_DOCKER_GID'])
  for (const [name, val] of Object.entries(values)) {
    process.env[name] = val
    if (fileExists && (name === 'AISTUDIO_UID' || name === 'AISTUDIO_GID')) continue
    const encoded = numericKeys.has(name) ? val : `'${val.replaceAll("'", "\\'")}'`
    const line = `${name}=${encoded}`
    const re = new RegExp(`^\\s*${name}\\s*=.*$`, 'm')
    if (re.test(content)) content = content.replace(re, line)
    else content += `\n${line}\n`
  }
  if (!fileExists || content !== readFileSync(bootstrapFile, 'utf8')) {
    writeFileSync(bootstrapFile, content, 'utf8')
  }
}

export function getGatewayUrl(): string {
  const config = getBootstrapConfig()
  const traefikEnv = join(stackRoot, 'infrastructure/configuration/services/traefik/local.env')
  const rawPort = process.env.AISTUDIO_PORT || readEnvValue(traefikEnv, 'AISTUDIO_PORT') || String(config.gateway.port)
  const port = Number(rawPort)
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('The gateway port is invalid.')
  return `http://${config.gateway.publicHost}:${port}/`
}

export function invokeCompose(args: string[]): void {
  const config = getBootstrapConfig()
  const proc = Bun.spawnSync([
    'docker', 'compose',
    '--project-name', config.docker.project,
    '--project-directory', stackRoot,
    '--file', join(stackRoot, 'compose.yaml'),
    ...args,
  ], { cwd: stackRoot, stdout: 'inherit', stderr: 'inherit' })
  if (proc.exitCode !== 0) {
    throw new Error(`Docker Compose failed (exit ${proc.exitCode}).`)
  }
}

export function clearDevelopmentRoute(): void {
  const dir = join(stackRoot, 'infrastructure/configuration/services/traefik/dynamic')
  const route = join(dir, 'aistudio-development.yaml')
  const lease = join(dir, 'aistudio-development.lease')
  if (!existsSync(route)) return
  const firstLine = readFileSync(route, 'utf8').split(/\r?\n/)[0] ?? ''
  const match = /^# AIStudio development ([a-zA-Z0-9-]+)$/.exec(firstLine)
  if (!match) throw new Error('The generated development route has an unrecognized owner.')
  if (existsSync(lease)) {
    try {
      const claim = JSON.parse(readFileSync(lease, 'utf8')) as { owner?: string; pid?: number }
      if (claim.owner === match[1] && claim.pid) {
        try {
          process.kill(claim.pid, 0)
          throw new Error('Another local Vite development server (bun run dev) is already running. Stop it first.')
        } catch (err) {
          if ((err as NodeJS.ErrnoException)?.code !== 'ESRCH') throw err
        }
      }
    } catch (err) {
      if (err instanceof Error && err.message.includes('already running')) throw err
    }
  }
  rmSync(route, { force: true })
  rmSync(lease, { force: true })
}

export function stopReleaseInterface(): void {
  initializeConfiguration()
  const config = getBootstrapConfig()
  const releaseOnly = config.groups.bootstrap.filter((id) => !config.groups.development.includes(id))
  if (releaseOnly.length) invokeCompose(['--profile', '*', 'stop', ...releaseOnly])
}

export function startBootstrap(options: { rebuild?: boolean; development?: boolean } = {}): string {
  initializeConfiguration()
  if (!options.development) clearDevelopmentRoute()
  const config = getBootstrapConfig()
  const services = options.development ? config.groups.development : config.groups.bootstrap
  const waitSeconds = String(Math.ceil(config.timings.commandTimeoutMs / 1000))
  console.log(options.development ? 'Preparing the infrastructure foundation...' : 'Preparing the release foundation and AIStudio interface...')
  const args = [
    'up', '--detach', '--build', '--wait', '--wait-timeout', waitSeconds,
    ...(options.rebuild ? ['--force-recreate'] : []),
    ...services,
  ]
  invokeCompose(args)
  return getGatewayUrl()
}

export async function waitForInterface(gateway: string): Promise<void> {
  const config = getBootstrapConfig()
  const deadline = Date.now() + config.timings.commandTimeoutMs
  const url = `${gateway.replace(/\/$/, '')}/health`
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(config.timings.healthTimeoutMs) })
      if (res.ok && ((await res.json()) as { ok?: boolean }).ok === true) return
    } catch { /* retry */ }
    await Bun.sleep(config.timings.pollMs)
  }
  throw new Error('The AIStudio interface did not become ready. Check the bootstrap containers in Docker.')
}

export function discoverDevBindHost(): string {
  const config = getBootstrapConfig()
  const netProc = Bun.spawnSync([
    'docker', 'network', 'ls',
    '--filter', `label=com.docker.compose.project=${config.docker.project}`,
    '--filter', 'label=com.docker.compose.network=default',
    '--format', '{{.ID}}',
  ], { stdout: 'pipe', stderr: 'pipe' })
  const networkIds = netProc.stdout.toString('utf8').trim().split(/\r?\n/).filter(Boolean)
  if (netProc.exitCode !== 0 || networkIds.length !== 1) {
    throw new Error('The AIStudio gateway network is not available. Run `bun run up` first.')
  }
  const osProc = Bun.spawnSync(['docker', 'info', '--format', '{{.OperatingSystem}}'], { stdout: 'pipe', stderr: 'pipe' })
  if (osProc.exitCode !== 0) throw new Error('Docker must be running for the development gateway.')
  const osName = osProc.stdout.toString('utf8').trim()
  if (process.platform === 'linux' && !osName.includes('Docker Desktop')) {
    const inspectProc = Bun.spawnSync(['docker', 'network', 'inspect', networkIds[0], '--format', '{{json .IPAM.Config}}'], { stdout: 'pipe', stderr: 'pipe' })
    if (inspectProc.exitCode !== 0) throw new Error('The project private Docker bridge could not be inspected.')
    const ipam = JSON.parse(inspectProc.stdout.toString('utf8')) as { Gateway?: string }[]
    const bind = ipam.find((c) => c.Gateway && !c.Gateway.includes(':'))?.Gateway
    const hostAddrs = new Set(Object.values(networkInterfaces()).flat().filter(Boolean).map((a) => a!.address))
    if (!bind || !hostAddrs.has(bind)) {
      throw new Error('Docker did not report a bridge address on this host. Local HMR will not bind a public interface.')
    }
    return bind
  }
  return '127.0.0.1'
}

if (import.meta.main) {
  const args = new Set(process.argv.slice(2))
  if (args.has('--init')) {
    initializeConfiguration()
    console.log('AIStudio configuration initialized.')
  } else {
    const gateway = startBootstrap({
      development: args.has('--dev') || args.has('--up'),
      rebuild: args.has('--rebuild'),
    })
    console.log(`AIStudio foundation ready: ${gateway}`)
  }
}

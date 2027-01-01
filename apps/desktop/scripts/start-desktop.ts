import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  getGatewayUrl,
  startBootstrap,
  stopReleaseInterface,
  waitForInterface,
} from '../../../infrastructure/conductor/scripts/bootstrap.ts'

const appRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const flags = new Set(process.argv.slice(2))
const development = flags.has('--dev') || flags.has('--development')
const servicesOnly = flags.has('--services-only')
const rebuild = flags.has('--rebuild')

function openBrowser(url: string) {
  const cmd = process.platform === 'darwin'
    ? ['open', url]
    : process.platform === 'win32'
    ? ['cmd', '/c', 'start', '', url]
    : ['xdg-open', url]
  try {
    Bun.spawn(cmd, { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore' })
  } catch {
    console.log(`Open AIStudio at: ${url}`)
  }
}

if (development) {
  stopReleaseInterface()
  const gateway = startBootstrap({ development: true, rebuild })
  if (!servicesOnly) {
    void waitForInterface(gateway).then(() => openBrowser(gateway)).catch(() => {})
  }
  const proc = Bun.spawn(['bun', 'run', resolve(appRoot, 'scripts/start-dev.ts')], {
    cwd: appRoot,
    stdin: 'inherit',
    stdout: 'inherit',
    stderr: 'inherit',
  })
  process.exit(await proc.exited)
}

const gateway = startBootstrap({ rebuild, development: false })
if (servicesOnly) {
  console.log(`AIStudio foundation started: ${gateway}`)
  process.exit(0)
}
await waitForInterface(gateway)
openBrowser(gateway)
console.log(`AIStudio: ${gateway}`)

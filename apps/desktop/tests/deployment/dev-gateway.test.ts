import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { readFileSync, existsSync } from 'node:fs'
import { join } from 'node:path'
import { developmentServerOptions, installDevelopmentRoute, lanHostsFromEnv, verifyDevelopmentGateway } from '../../src/desktop/dev-gateway.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('development gateway probe is bounded and reports host ingress failure before a route is published', async () => {
  const options = { bind: '172.20.6.1', port: 3100, project: 'fixture', gatewayService: 'traefik', dockerTimeoutMs: 5000, healthTimeoutMs: 2000, outputBytes: 16384 }
  const calls: string[][] = []
  await verifyDevelopmentGateway(options, (args, timeout) => { assert(timeout === 5000); calls.push(args); return Promise.resolve(args[0] === 'ps' ? 'fixture-gateway' : '{"ok":true}') })
  assert(calls[1].includes('http://172.20.6.1:3100/health') && calls[1].includes('2'))
  let rejected = false
  try { await verifyDevelopmentGateway(options, (args) => args[0] === 'ps' ? Promise.resolve('fixture-gateway') : Promise.reject(new Error('timed out'))) }
  catch (error) { rejected = error instanceof Error && error.message.includes('host firewall') && error.message.includes('No development route was installed') }
  assert(rejected)
  rejected = false
  try { await verifyDevelopmentGateway(options, () => Promise.resolve('')) }
  catch (error) { rejected = error instanceof Error && error.message.includes('docker compose up') }
  assert(rejected, 'A missing foundation gives the Compose command instead of attempting to launch containers.')
})

test('development listener stays private and HMR uses the public gateway port', () => {
  const options = developmentServerOptions('172.17.0.1', 'http://127.0.0.1:4300', 3100, 'traefik')
  assert(options.host === '172.17.0.1' && options.port === 3100 && options.strictPort)
  assert(!('host' in options.hmr) && options.hmr.clientPort === 4300, 'HMR follows the page\'s own host, so a LAN browser gets it too')
  assert(options.allowedHosts.includes('traefik'), 'Internal authenticated repository requests use the same gateway.')
  const lan = developmentServerOptions('172.17.0.1', 'http://127.0.0.1:4300', 3100, 'traefik', lanHostsFromEnv('AISTUDIO_PORT=4300\nAISTUDIO_LAN_HOSTS="Archlinux.home.lab, other.lan"\n'))
  assert(lan.allowedHosts.includes('archlinux.home.lab') && lan.allowedHosts.includes('other.lan'), 'LAN host names from the gateway settings are allowed')
  for (const host of ['', '0.0.0.0', '::', '[::]']) {
    let rejected = false
    try { developmentServerOptions(host, 'http://127.0.0.1:3000', 3100, 'traefik') } catch { rejected = true }
    assert(rejected, 'A wildcard public listener must never be accepted.')
  }
})

test('development routes are removed on disposal without deleting a newer Vite owner', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-dev-route-'))
  try {
    const file = join(root, 'aistudio-development.yaml')
    const first = installDevelopmentRoute(root, 3100, 'first-instance', '172.17.0.1')
    const value = JSON.parse(readFileSync(file, 'utf8').split('\n').slice(1).join('\n'))
    assert(value.http.services['aistudio-development'].loadBalancer.servers[0].url === 'http://172.17.0.1:3100', 'Linux uses its discovered bind directly, independent of daemon host-gateway overrides.')
    assert(existsSync(join(root, 'aistudio-development.lease')))
    assert(value.http.routers['aistudio-development'].priority > 1)
    const second = installDevelopmentRoute(root, 3100, 'second-instance')
    first()
    assert(existsSync(file), 'An old server close must preserve the replacement route.')
    second()
    assert(!existsSync(file), 'The current server close must remove its route.')
    assert(!existsSync(join(root, 'aistudio-development.lease')))
    second()
  } finally { await rm(root, { recursive: true, force: true }) }
})

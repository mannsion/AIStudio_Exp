import { test } from 'bun:test'
import { act, StrictMode } from 'react'
import { withDom } from '../support/dom.ts'
import { useRuntimeInstallation, type RuntimeInstallation, type RuntimeInstallationInput } from '../../src/hooks/use-runtime-installation.ts'
import { RuntimeInstallationAction } from '../../src/components/runtime-setup/runtime-installation-action.tsx'
import type { SetupStatus } from '../../../../infrastructure/conductor/contracts/setup-status.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function deferred<T>() {
  let resolve!: (value: T) => void, reject!: (cause: Error) => void
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
function status(): SetupStatus {
  return { required: true, complete: false, fingerprint: 'current', requiredServices: [], revision: 'saved', stage: 'services', ready: false,
    libraryServiceId: 'library', services: [], issues: [], installOperation: null,
    weightroom: { home: '/fixture/library', defaultHome: '/fixture/library', defaultSource: 'cache', ready: true, credentials: { hf: true, civitai: true }, requiredCredentials: ['hf', 'civitai'], error: null, models: 1, operation: null },
  }
}
const operation = (phase: 'checking' | 'services', message: string): NonNullable<SetupStatus['installOperation']> => ({ state: 'running', phase, message, error: null, elapsedMs: 12_000 })

test('runtime installation follows delayed services and verification through server verification with one click', () => withDom(async (document) => {
  const { createRoot } = await import('react-dom/client')
  const root = createRoot(document.getElementById('root')!)
  let installs = 0
  const admission = deferred<SetupStatus>()
  const input: RuntimeInstallationInput = {
    status: status(), available: true, blocked: false,
    install: () => { installs++; return admission.promise },
    refresh: async () => input.status, accept: (value) => { input.status = value },
  }
  function Fixture() { return <RuntimeInstallationAction installation={useRuntimeInstallation(input)} disabled={false} ready={Boolean(input.status?.ready)} /> }
  const render = () => act(async () => { root.render(<StrictMode><Fixture /></StrictMode>) })
  const button = () => document.querySelector('button')!
  try {
    await render()
    await act(async () => { button().click(); button().click() })
    assert(installs === 1 && button().disabled)
    await act(async () => { admission.resolve({ ...status(), installOperation: operation('services', 'Starting required services…') }) })
    for (let poll = 0; poll < 3; poll++) { input.status = { ...input.status! }; await render(); await act(async () => { button().click() }) }
    assert(installs === 1 && button().disabled && document.body.textContent?.includes('Starting required services'), 'Delayed infrastructure startup must not require or admit another Start')
    input.status = { ...input.status!, installOperation: operation('checking', 'Verifying the required services…') }
    await render()
    assert(installs === 1 && document.body.textContent?.includes('Verifying the required services'))
    input.status = { ...input.status!, ready: true, complete: true, installOperation: { ...input.status!.installOperation!, state: 'complete', message: 'Runtime preparation is complete.' } }
    await render()
    assert(installs === 1 && input.status.ready && button().textContent === 'Runtime ready', 'Server readiness completes the original action without another installation call')
    await render(); await render()
    assert(installs === 1, 'Repeated readiness polls cannot issue duplicate operations')
  } finally { await act(async () => { root.unmount() }) }
}))

test('runtime installation preserves paused preparation and retries terminal failures only explicitly', () => withDom(async (document) => {
  const { createRoot } = await import('react-dom/client')
  const root = createRoot(document.getElementById('root')!)
  let installs = 0
  const start = deferred<SetupStatus>()
  const input: RuntimeInstallationInput = {
    status: { ...status(), installOperation: operation('services', 'Starting required services…') }, available: true, blocked: false,
    install: () => { installs++; return start.promise }, refresh: async () => input.status, accept: (value) => { input.status = value },
  }
  let controller!: RuntimeInstallation
  function Fixture() {
    controller = useRuntimeInstallation(input)
    return <RuntimeInstallationAction installation={controller} disabled={false} ready={false} />
  }
  const render = () => act(async () => { root.render(<Fixture />) })
  const button = (text: string) => [...document.querySelectorAll('button')].find((button) => button.textContent === text)!
  try {
    await render()
    assert(button('Preparing runtime…').disabled, 'A running coordinator blocks duplicate starts')
    input.status = { ...input.status!, installOperation: { ...input.status!.installOperation!, state: 'paused', message: 'Preparation is paused.' } }
    await render()
    assert(button('Preparation paused').disabled && installs === 0)
    input.status = { ...input.status!, installOperation: { ...input.status!.installOperation!, state: 'failed', error: 'A service could not start.', message: 'Preparation stopped.' } }
    await render(); await render()
    assert(installs === 0 && document.querySelector('[role="alert"]')?.textContent === 'A service could not start.')
    await act(async () => { button('Retry preparation').click(); button('Retry preparation').click() })
    assert(installs === 1 && !document.querySelector('[role="alert"]'), 'An explicit retry clears the prior error and admits only one request')
    await act(async () => { start.resolve({ ...input.status!, installOperation: operation('checking', 'Verifying the required services…') }) })
    assert(button('Preparing runtime…').disabled)
  } finally { await act(async () => { root.unmount() }) }
}))

test('runtime installation reload under StrictMode only observes server progress and verification', () => withDom(async (document) => {
  const { createRoot } = await import('react-dom/client')
  const root = createRoot(document.getElementById('root')!)
  let requests = 0
  const input: RuntimeInstallationInput = {
    status: { ...status(), installOperation: { ...operation('checking', 'Runtime preparation is complete.'), state: 'complete' } }, available: true, blocked: false,
    install: () => { requests++; throw new Error('Polling and remount must not start services') },
    refresh: async () => { requests++; return input.status }, accept: (value) => { input.status = value },
  }
  function Fixture() { return <RuntimeInstallationAction installation={useRuntimeInstallation(input)} disabled={false} ready={Boolean(input.status?.ready)} /> }
  try {
    await act(async () => { root.render(<StrictMode><Fixture /></StrictMode>) })
    assert(requests === 0 && !input.status?.ready, 'An observed operation alone can make the client persist a setup receipt')
    input.status = { ...input.status!, ready: true, complete: true, stage: 'ready' }
    await act(async () => { root.render(<StrictMode><Fixture /></StrictMode>) })
    assert(requests === 0 && document.querySelector('button')?.textContent === 'Runtime ready', 'Only server verification opens the runtime')
  } finally { await act(async () => { root.unmount() }) }
}))

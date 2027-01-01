import { test } from 'bun:test'
import { act } from 'react'
import { withDom } from '../support/dom.ts'
import { useWeightroomStartup, type WeightroomStartupInput } from '../../src/hooks/use-weightroom-startup.ts'
import { WeightroomStartupAction } from '../../src/components/runtime-setup/weightroom-startup-action.tsx'
import type { SetupStatus } from '../../../../infrastructure/conductor/contracts/setup-status.ts'
import type { WeightroomSetupStatus } from '../../../../infrastructure/conductor/contracts/runtime-setup.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function deferred<T>() {
  let resolve!: (value: T) => void, reject!: (cause: Error) => void
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
const library = (): WeightroomSetupStatus => ({ home: null, defaultHome: '/fixture/models', defaultSource: 'cache', ready: false, credentials: { hf: true, civitai: true }, requiredCredentials: ['hf', 'civitai'], error: null, operation: null, models: null })
// The controller consumes only Weightroom state from the whole setup response.
const response = (weightroom: WeightroomSetupStatus): SetupStatus => ({ weightroom } as SetupStatus)

test('Weightroom startup admits one click, follows a slow operation after timeout and continues without restarting', () => withDom(async (document) => {
  const { createRoot } = await import('react-dom/client')
  const root = createRoot(document.getElementById('root')!)
  const save = deferred<SetupStatus>(), start = deferred<SetupStatus>()
  let saves = 0, starts = 0, refreshes = 0, continued = 0
  const observed = { ...library(), home: '/fixture/models', operation: { phase: 'starting' as const, message: 'private internal message', elapsedMs: 45_000 } }
  const input: WeightroomStartupInput = {
    status: library(), request: { revision: 'first', home: '/fixture/models', credentials: { hf: 'new-fixture-token' } }, blocked: false,
    configure: () => { saves++; return save.promise }, start: () => { starts++; return start.promise },
    refresh: async () => { refreshes++; return response(observed) },
    accept: (value) => { input.status = value.weightroom },
    saved: () => { input.request = { ...input.request!, credentials: {} } },
  }
  function Fixture() {
    const startup = useWeightroomStartup(input)
    return <WeightroomStartupAction startup={startup} disabled={false} canContinue={true} onContinue={() => continued++} />
  }
  const render = () => act(async () => { root.render(<Fixture />) })
  const button = () => document.querySelector('button')!
  try {
    await render()
    assert(button().textContent === 'Start Weightroom')
    await act(async () => { button().click(); button().click() })
    assert(saves === 1 && starts === 0 && button().disabled && button().textContent?.includes('Saving'), 'Rapid repeated clicks cannot create duplicate save/start requests')
    await act(async () => { save.resolve(response({ ...library(), home: '/fixture/models' })) })
    assert(starts === 1 && button().disabled && button().textContent?.includes('Starting'), 'The action must remain disabled while the start request is outstanding')
    assert(!input.request?.credentials?.hf, 'Saved credential drafts clear before the slow start finishes')
    await act(async () => { start.reject(new Error('The start response timed out.')) })
    assert(refreshes === 1 && button().disabled && !document.querySelector('[role="alert"]'), 'Current observed progress supersedes a stale request timeout')
    for (let poll = 0; poll < 3; poll++) { input.status = { ...observed }; await render(); await act(async () => { button().click() }) }
    assert(saves === 1 && starts === 1, 'Polling must not enable repeated starts for the same active operation')
    input.status = { ...observed, operation: { phase: 'launching', message: 'private broker handoff', elapsedMs: 65_000 } }
    await render()
    assert(document.body.textContent?.includes('Starting the model library') && document.body.textContent?.includes('1m 5s elapsed') && !document.body.textContent?.includes('handoff'), 'The screen describes the current stage and elapsed time without private transport terminology')
    input.status = { ...observed, ready: true, operation: null, models: 2 }
    await render()
    assert(button().textContent?.includes('Continue') && !button().disabled && !document.querySelector('[role="alert"]'))
    await act(async () => { button().click() })
    assert(continued === 1 && starts === 1 && saves === 1, 'An unchanged ready library continues without re-saving credentials or restarting')
  } finally { await act(async () => { root.unmount() }) }
}))

test('Weightroom terminal failure retries without resaving and a later explicit edit can restart it', () => withDom(async (document) => {
  const { createRoot } = await import('react-dom/client')
  const root = createRoot(document.getElementById('root')!)
  let saves = 0, starts = 0
  const retry = deferred<SetupStatus>()
  const input: WeightroomStartupInput = {
    status: { ...library(), home: '/fixture/models', error: 'The model library could not start.' }, request: { revision: 'saved', home: '/fixture/models' }, blocked: false,
    configure: async () => { saves++; if (input.request!.home === '/fixture/invalid') throw new Error('The selected library location is invalid.'); return response({ ...library(), home: input.request!.home }) },
    start: () => { starts++; return starts === 1 ? retry.promise : Promise.resolve(response({ ...library(), home: input.request!.home, ready: true })) },
    refresh: async () => response(input.status!), accept: (value) => { input.status = value.weightroom }, saved() {},
  }
  function Fixture() { return <WeightroomStartupAction startup={useWeightroomStartup(input)} disabled={false} canContinue={true} onContinue={() => {}} /> }
  const render = () => act(async () => { root.render(<Fixture />) })
  const button = () => document.querySelector('button')!
  try {
    await render()
    assert(button().textContent === 'Retry Weightroom' && document.querySelector('[role="alert"]'))
    await act(async () => { button().click(); button().click() })
    assert(starts === 1 && saves === 0 && button().disabled && !document.querySelector('[role="alert"]'), 'Retry clears the previous failure immediately and preserves saved credentials')
    await act(async () => { retry.resolve(response({ ...library(), home: '/fixture/models', ready: true })) })
    assert(button().textContent?.includes('Continue'))
    input.request = { ...input.request!, home: '/fixture/other-models' }
    await render()
    assert(button().textContent === 'Save changes and restart')
    await act(async () => { button().click(); button().click() })
    assert(saves === 1 && starts === 2, 'An explicit library change is applied exactly once')
    input.request = { ...input.request!, home: '/fixture/invalid' }
    await render()
    await act(async () => { button().click() })
    assert(document.querySelector('[role="alert"]')?.textContent?.includes('location is invalid') && starts === 2, 'An unchanged running library cannot hide a rejected configuration edit')
  } finally { await act(async () => { root.unmount() }) }
}))

test('Weightroom startup stops its continuation after the setup view unmounts', () => withDom(async (document) => {
  const { createRoot } = await import('react-dom/client')
  const root = createRoot(document.getElementById('root')!)
  const save = deferred<SetupStatus>()
  let starts = 0, accepted = 0
  const input: WeightroomStartupInput = {
    status: library(), request: { revision: 'first', home: '/fixture/models' }, blocked: false,
    configure: () => save.promise, start: async () => { starts++; return response(library()) }, refresh: async () => undefined,
    accept: () => { accepted++ }, saved() {},
  }
  function Fixture() { return <WeightroomStartupAction startup={useWeightroomStartup(input)} disabled={false} canContinue={true} onContinue={() => {}} /> }
  await act(async () => { root.render(<Fixture />) })
  await act(async () => { document.querySelector('button')!.click() })
  await act(async () => { root.unmount() })
  await act(async () => { save.resolve(response({ ...library(), home: '/fixture/models' })) })
  assert(starts === 0 && accepted === 0, 'Lock/unmount cannot send a delayed start or rehydrate setup after a completed save')
}))

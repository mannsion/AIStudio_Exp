import { test } from 'bun:test'
import { publish, resetBusForTests } from '../../src/server/events/bus.ts'
import { attachSession, detachSession, resetSessions } from '../../src/server/workspaces/sessions.ts'
import {
  pushWeightroomConfiguration, resetPushedRevision, resetWeightroomConfigurePushForTests, setWeightroomReachable, startWeightroomConfigurePush,
} from '../../src/server/weightroom/configure.ts'
import type { WeightroomConfiguration } from '../../src/lib/engines/weightroom.ts'
import type { WeightroomClient } from '../../src/server/weightroom/client.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function flush() {
  await new Promise((resolve) => setTimeout(resolve, 5))
}

/** A fake Weightroom `configure` endpoint: records every push and can be told to fail once. */
function fakeClient() {
  const pushed: WeightroomConfiguration[] = []
  let failNext = false
  const client = {
    configure: async (configuration: WeightroomConfiguration) => {
      if (failNext) { failNext = false; throw new Error('weightroom unavailable') }
      pushed.push(configuration)
      return configuration
    },
    configuration: async () => pushed.at(-1) ?? {},
  } as unknown as WeightroomClient
  return { client, pushed, failOnce: () => { failNext = true } }
}

function reset() {
  resetBusForTests()
  resetSessions()
  resetWeightroomConfigurePushForTests()
}

test('pushWeightroomConfiguration pushes once, then skips a second push with the same configuration', async () => {
  reset()
  const { client, pushed } = fakeClient()
  let allowed = false
  const configuration = async (): Promise<WeightroomConfiguration> => ({ rules: [{ kinds: ['checkpoint'], families: [{ is: 'sdxl' }] }], nsfw: { allowed }, by: 'AIStudio' })

  await setWeightroomReachable(true, { client, configuration })
  assert(pushed.length === 1, 'becoming reachable pushes, always')

  await pushWeightroomConfiguration({ client, configuration })
  assert(pushed.length === 1, 'an unchanged configuration is skipped (same revision)')

  allowed = true
  await pushWeightroomConfiguration({ client, configuration })
  assert(pushed.length === 2, 'a changed configuration (nsfw ceiling flipped) pushes again')
})

test('resetPushedRevision forces the next push through even with an unchanged configuration (reconnect)', async () => {
  reset()
  const { client, pushed } = fakeClient()
  const configuration = async (): Promise<WeightroomConfiguration> => ({ rules: [], nsfw: { allowed: true }, by: 'AIStudio' })

  await setWeightroomReachable(true, { client, configuration })
  await pushWeightroomConfiguration({ client, configuration })
  assert(pushed.length === 1)

  resetPushedRevision()
  await pushWeightroomConfiguration({ client, configuration })
  assert(pushed.length === 2, 'after a reconnect the next push is never skipped as already-accepted')
})

test('a failed push is never thrown into the caller', async () => {
  reset()
  const { client, failOnce } = fakeClient()
  failOnce()
  const configuration = async (): Promise<WeightroomConfiguration> => ({ nsfw: { allowed: false }, by: 'AIStudio' })
  await setWeightroomReachable(true, { client, configuration }) // must not throw
})

test('nothing is attempted while Weightroom is unreachable; the next connection brings it up to date', async () => {
  reset()
  const { client, pushed } = fakeClient()
  const configuration = async (): Promise<WeightroomConfiguration> => ({ nsfw: { allowed: false }, by: 'AIStudio' })
  startWeightroomConfigurePush({ client, configuration })
  publish('global', 'settings.changed', { ids: ['app/catalog'] })
  await pushWeightroomConfiguration({ client, configuration })
  await flush()
  assert(pushed.length === 0, 'no push (and no failure) before Weightroom connects')
  await setWeightroomReachable(true, { client, configuration })
  assert(pushed.length === 1, 'connecting pushes')
  await setWeightroomReachable(false)
  publish('global', 'settings.changed', { ids: ['app/catalog'] })
  await flush()
  assert(pushed.length === 1, 'gone again: no attempts')
  await setWeightroomReachable(true, { client, configuration })
  assert(pushed.length === 2, 'a reconnection pushes even an unchanged configuration (Weightroom may have restarted)')
})

test('startWeightroomConfigurePush re-pushes on app/catalog settings.changed and on app/plugins settings.changed, not on unrelated ids', async () => {
  reset()
  const { client, pushed } = fakeClient()
  let revision = 0
  const configuration = async (): Promise<WeightroomConfiguration> => ({ nsfw: { allowed: false }, by: `rev-${revision}` })

  startWeightroomConfigurePush({ client, configuration })
  await setWeightroomReachable(true, { client, configuration })
  assert(pushed.length === 1, 'connecting pushes once')

  publish('global', 'settings.changed', { ids: ['app/startup'] })
  await flush()
  assert(pushed.length === 1, 'an unrelated settings id does not trigger a push (and the configuration did not change anyway)')

  revision = 1
  publish('global', 'settings.changed', { ids: ['app/catalog'] })
  await flush()
  assert(pushed.length === 2, 'app/catalog settings.changed triggers a re-push')

  revision = 2
  publish('global', 'settings.changed', { ids: ['app/plugins'] })
  await flush()
  assert(pushed.length === 3, 'app/plugins settings.changed triggers a re-push')
})

test('opening and closing a workspace triggers a push, and an open workspace\'s own settings.changed triggers one too', async () => {
  reset()
  const { client, pushed } = fakeClient()
  let revision = 0
  const configuration = async (): Promise<WeightroomConfiguration> => ({ nsfw: { allowed: false }, by: `rev-${revision}` })

  startWeightroomConfigurePush({ client, configuration })
  await setWeightroomReachable(true, { client, configuration })
  const afterStart = pushed.length

  revision = 1
  attachSession('tab-a', 'store-1')
  await flush()
  assert(pushed.length === afterStart + 1, 'opening a workspace pushes again')

  revision = 2
  publish('workspace:store-1', 'settings.changed', { ids: ['workspace/settings'] })
  await flush()
  assert(pushed.length === afterStart + 2, 'the open workspace\'s own settings.changed pushes again')

  revision = 3
  detachSession('tab-a')
  await flush()
  assert(pushed.length === afterStart + 3, 'closing the workspace pushes again (the ceiling may now be lower)')

  // After detaching, that workspace's settings events are no longer watched.
  revision = 4
  publish('workspace:store-1', 'settings.changed', { ids: ['workspace/settings'] })
  await flush()
  assert(pushed.length === afterStart + 3, 'a closed workspace\'s settings changes are no longer followed')
})

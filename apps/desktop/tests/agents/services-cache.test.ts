import { test } from 'bun:test'
import { createAgentServices, type AgentServiceDependencies } from '../../src/server/agents/services.ts'
import type { PluginBackend } from '../../src/server/plugins/backend.ts'
import { TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('plugin backends built with policies are cached per workspace, never reused for another workspace', async () => {
  let open = 'workspace-a'
  const built: string[] = []
  // a plugin's captured stores bind the workspace open when it is built
  const backends = (policies?: unknown) => {
    if (policies) built.push(open)
    return Promise.resolve([] as readonly PluginBackend[])
  }
  const deps = { backends, workspace: () => open } as unknown as AgentServiceDependencies
  await createAgentServices(deps, TEST_POLICIES, 'image-edit')
  await createAgentServices(deps, TEST_POLICIES, 'image-edit')
  assert(built.join() === 'workspace-a', `the same workspace with the same policies reuses its backends: ${built.join()}`)
  open = 'workspace-b'
  await createAgentServices(deps, TEST_POLICIES, 'image-edit')
  assert(built.join() === 'workspace-a,workspace-b', `another workspace builds its own: ${built.join()}`)
  open = 'workspace-a'
  await createAgentServices(deps, TEST_POLICIES, 'image-edit')
  assert(built.length === 2, 'and going back finds the first one again')
})

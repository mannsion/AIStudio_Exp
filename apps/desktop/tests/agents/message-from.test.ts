import { test } from 'bun:test'
import * as v from 'valibot'
import { messageLine } from '../../src/lib/agents/context.ts'
import { createAgentValidation } from '../../src/lib/agents/validation.ts'
import { TEST_POLICIES } from '../support/settings.ts'
import type { AgentMessage } from '../../src/lib/agents/types.ts'

const message: AgentMessage = { id: crypto.randomUUID(), role: 'user', content: 'Redraw the end frame.', createdAt: Date.now() }

test('a delegated request is written with its sender in the conversation', () => {
  if (!messageLine(message).startsWith('user: ')) throw new Error('user lines keep "user:"')
  if (!messageLine({ ...message, from: 'video-scripts' }).startsWith('video-scripts: Redraw')) throw new Error('the sender replaces "user:"')
  if (!messageLine({ ...message, role: 'assistant', from: 'x' }).startsWith('assistant: ')) throw new Error('assistant lines are unchanged')
})

test('saved messages accept an agent sender and reject a malformed one', () => {
  const { agentMessageSchema } = createAgentValidation(TEST_POLICIES)
  v.parse(agentMessageSchema, { ...message, from: 'video-scripts' })
  if (v.safeParse(agentMessageSchema, { ...message, from: '' }).success) throw new Error('an empty sender is invalid')
  // a label an older build saved reads as its id, so one bad value never hides a whole conversation
  const read = v.parse(agentMessageSchema, { ...message, from: 'Drive finished' }) as AgentMessage
  if (read.from !== 'drive-finished') throw new Error(`a saved label reads as an id, got ${read.from}`)
})

test('an activity may show one picture of a feature record, and nothing that is not an id', () => {
  const { agentActivitySchema } = createAgentValidation(TEST_POLICIES)
  const activity = { id: crypto.randomUUID(), kind: 'look', label: 'Front · muscle', status: 'done', detail: null, targetId: crypto.randomUUID(), at: Date.now() }
  v.parse(agentActivitySchema, { ...activity, imageId: crypto.randomUUID() })
  v.parse(agentActivitySchema, { ...activity, imageId: `look/${crypto.randomUUID()}/front_left` })
  for (const imageId of ['look/../x/front', `look/${crypto.randomUUID()}/front/../../x`, 'front', `LOOK/${crypto.randomUUID()}/front`]) {
    if (v.safeParse(agentActivitySchema, { ...activity, imageId }).success) throw new Error(`${imageId} is not a picture id`)
  }
})

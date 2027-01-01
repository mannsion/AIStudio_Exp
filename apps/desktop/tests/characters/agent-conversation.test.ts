import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { deepStrictEqual, equal, rejects } from 'node:assert/strict'
import { parsePolicies } from '../../src/lib/policies/schema.ts'
import { libraryConversationFile } from '../../src/plugins/characters/contracts/targets.ts'
import { createLibraryConversationStore } from '../../src/plugins/characters/server/agent/conversation-store.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'

/** Bit's one conversation: the workspace's, in `characters/bit/`, the same on the Characters page and in every studio. */

test('Bit\'s conversation is one per workspace, beside the characters, and keeps its overrides', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'characters-conversation-'))
  try {
    const policies = parsePolicies(JSON.parse(await readFile(new URL('../../defaultSettings/app/policies.json', import.meta.url), 'utf8')).value)
    const store = createLibraryConversationStore(createDiskFileStore(dir), async () => policies)
    const id = crypto.randomUUID()
    const empty = await store.get(id)
    equal(empty.name, 'Characters')
    deepStrictEqual(empty.messages, [])
    await store.appendMessages(id, [{ id: '0190a0a0-0000-7000-8000-000000000001', role: 'user', content: 'Make Sukki', createdAt: 1, status: 'pending' }])
    await store.setOverrides!(id, { systemPrompt: 'Be brief.' })
    const saved = await store.get(id)
    equal(saved.messages.length, 1)
    equal(saved.overrides?.systemPrompt, 'Be brief.')
    // the file is the one the Characters page's Bit already used, so a workspace's earlier chat there continues
    equal(libraryConversationFile(id), `characters/bit/${id}/conversation.json`)
    equal(JSON.parse(await readFile(`${dir}/characters/bit/${id}/conversation.json`, 'utf8')).messages[0].content, 'Make Sukki')
    await store.clearConversation(id, null)
    deepStrictEqual((await store.get(id)).messages, [])
    await rejects(() => store.get('../escape'), /Invalid UUID/i)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

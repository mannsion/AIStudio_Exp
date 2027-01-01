import * as v from 'valibot'
import { emptyMemory } from '~/lib/agents/context'
import { appendMessages, clearConversation, deleteFailedMessage, failPendingMessages, finishMessage, retryFailedMessage, setMemory, updateMessage } from '~/lib/agents/conversation'
import type { AgentMessage } from '~/lib/agents/types'
import { agentIdSchema, createAgentValidation } from '~/lib/agents/validation'
import type { AppPolicies } from '~/lib/policies/schema'
import type { SubjectDocument, SubjectStore } from '~/server/agents/subjects'
import { readPolicies } from '~/server/policies/store'
import { createAssetDocuments } from '~/server/storage/asset-validation'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { activeFileStore } from '~/server/workspaces/session'
import { conversationFile, sessionFile } from '../contracts/storage'

/** The agent's conversation store: the subject store, and a copy captured for a turn. */
export type ScriptsConversationStore = SubjectStore & { capture(policies?: AppPolicies): Promise<ScriptsConversationStore> }

const FULL = 'This conversation reached its storage limit. Start fresh by deleting its oldest messages.'

/**
 * The agent's conversation: one document per Scripts session (conversation.json beside session.json), created on the first
 * message. It holds nothing but the conversation; the session is the Scripts store's.
 */
function createBoundStore(source: FileStore, policies: AppPolicies): SubjectStore {
  const files = () => createFiles(source)
  const documents = createAssetDocuments(files)
  const stored = createAgentValidation(null)
  const schema = v.strictObject({ id: agentIdSchema, name: v.string(), messages: v.array(stored.agentMessageSchema), memory: stored.agentMemorySchema })
  const file = (id: string) => conversationFile(v.parse(agentIdSchema, id))
  // the document is named after its session
  const nameOf = async (id: string) => {
    const value = await documents.read(sessionFile(v.parse(agentIdSchema, id))).catch(() => null) as { name?: unknown } | null
    return typeof value?.name === 'string' ? value.name : 'Script'
  }
  async function read(id: string): Promise<SubjectDocument> {
    const value = await documents.read(file(id))
    const name = await nameOf(id)
    return value ? { ...(v.parse(schema, value) as SubjectDocument), name } : { id, name, messages: [], memory: emptyMemory() }
  }
  // an operation that changes nothing writes nothing: a write is an event every reader refetches on
  const change = (id: string, next: (doc: SubjectDocument) => SubjectDocument) => files().serial(async () => {
    const current = await read(id)
    const doc = next(current)
    if (doc !== current) await documents.write(file(id), doc, policies.storage.sessionBytes)
    return doc
  })
  const limit = policies.history.messages
  return {
    get: (id) => files().serial(() => read(id)),
    appendMessages: (id, messages: AgentMessage[]) => change(id, (doc) => appendMessages(doc, messages, limit, FULL)),
    retryMessage: (id, messageId, replacement) => change(id, (doc) => retryFailedMessage(doc, messageId, replacement, limit, FULL)),
    finishMessage: (id, messageId, outcome) => change(id, (doc) => finishMessage(doc, messageId, outcome, policies.agents.traceSavedChars)),
    updateMessage: (id, messageId, patch) => change(id, (doc) => updateMessage(doc, messageId, patch)),
    failPendingMessages: (id, reason) => change(id, (doc) => failPendingMessages(doc, reason) ?? doc),
    setMemory: (id, memory) => change(id, (doc) => setMemory(doc, v.parse(createAgentValidation(policies).agentMemorySchema, memory))),
    deleteMessage: (id, messageId) => change(id, (doc) => deleteFailedMessage(doc, messageId)),
    clearConversation: (id, keepMessageId) => change(id, (doc) => clearConversation(doc, keepMessageId)),
  }
}

/** Bound to whichever workspace is open (or, captured, to the one open when a turn started). */
export function createScriptsConversationStore(source: FileStore | (() => FileStore) = activeFileStore, policies: () => Promise<AppPolicies> = readPolicies): ScriptsConversationStore {
  const bound = async () => createBoundStore(typeof source === 'function' ? source() : source, await policies())
  const call = <K extends keyof SubjectStore>(name: K) => (async (...args: unknown[]) => ((await bound())[name] as (...values: unknown[]) => unknown)(...args)) as SubjectStore[K]
  return {
    async capture(captured?: AppPolicies) {
      const workspace = typeof source === 'function' ? source() : source
      const snapshot = structuredClone(captured ?? await policies())
      return createScriptsConversationStore(workspace, async () => snapshot)
    },
    get: call('get'), appendMessages: call('appendMessages'), retryMessage: call('retryMessage'), finishMessage: call('finishMessage'),
    updateMessage: call('updateMessage'), failPendingMessages: call('failPendingMessages'), setMemory: call('setMemory'), deleteMessage: call('deleteMessage'),
    clearConversation: call('clearConversation'),
  }
}

export const scriptsConversations = createScriptsConversationStore()

import * as v from 'valibot'
import { emptyMemory } from '~/lib/agents/context'
import {
  appendMessages, clearConversation, deleteFailedMessage, failPendingMessages, finishMessage,
  retryFailedMessage, setMemory, updateMessage,
} from '~/lib/agents/conversation'
import { createAgentSessionOverridesSchema } from '~/lib/agents/override-validation'
import type { AgentMessage } from '~/lib/agents/types'
import { createAgentValidation } from '~/lib/agents/validation'
import type { AppPolicies } from '~/lib/policies/schema'
import type { SubjectDocument, SubjectStore } from '~/server/agents/subjects'
import { readPolicies } from '~/server/policies/store'
import { createAssetDocuments } from '~/server/storage/asset-validation'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { activeFileStore } from '~/server/workspaces/session'
import { soundLibraryConversationFile, soundSessionConversationFile } from '../contracts/storage'
import { isSoundId } from './store'

const FULL = 'This conversation reached its storage limit. Start fresh by deleting its oldest messages.'

export type SoundConversationStore = SubjectStore & { capture(policies?: AppPolicies): Promise<SoundConversationStore> }

function createBoundStore(
  source: FileStore,
  policies: AppPolicies,
  fileFor: (id: string) => string,
  fallbackName: string,
): SubjectStore {
  const files = () => createFiles(source)
  const documents = createAssetDocuments(files)
  const stored = createAgentValidation(null)
  const idSchema = v.pipe(v.string(), v.check(isSoundId, 'Invalid conversation subject id.'))
  const schema = v.strictObject({
    id: idSchema,
    name: v.string(),
    messages: v.array(stored.agentMessageSchema),
    memory: stored.agentMemorySchema,
    overrides: v.optional(createAgentSessionOverridesSchema()),
  })
  const path = (id: string) => fileFor(v.parse(idSchema, id))

  async function read(id: string): Promise<SubjectDocument> {
    const value = await documents.read(path(id))
    return value
      ? { ...(v.parse(schema, value) as SubjectDocument) }
      : { id, name: fallbackName, messages: [], memory: emptyMemory() }
  }

  const change = (id: string, next: (doc: SubjectDocument) => SubjectDocument) => files().serial(async () => {
    const current = await read(id)
    const doc = next(current)
    if (doc !== current) await documents.write(path(id), doc, policies.storage.sessionBytes)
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
    setOverrides: (id, overrides) => change(id, (doc) => ({
      ...doc,
      overrides: v.parse(createAgentSessionOverridesSchema(policies.validation.instructionChars), overrides),
    })),
  }
}

function createStore(
  fileFor: (id: string) => string,
  fallbackName: string,
  source: FileStore | (() => FileStore) = activeFileStore,
  policies: () => Promise<AppPolicies> = readPolicies,
): SoundConversationStore {
  const bound = async () => createBoundStore(typeof source === 'function' ? source() : source, await policies(), fileFor, fallbackName)
  const call = <K extends keyof SubjectStore>(name: K) =>
    (async (...args: unknown[]) => ((await bound())[name] as (...values: unknown[]) => unknown)(...args)) as SubjectStore[K]
  return {
    async capture(captured?: AppPolicies) {
      const workspace = typeof source === 'function' ? source() : source
      const snapshot = structuredClone(captured ?? await policies())
      return createStore(fileFor, fallbackName, workspace, async () => snapshot)
    },
    get: call('get'),
    appendMessages: call('appendMessages'),
    retryMessage: call('retryMessage'),
    finishMessage: call('finishMessage'),
    updateMessage: call('updateMessage'),
    failPendingMessages: call('failPendingMessages'),
    setMemory: call('setMemory'),
    deleteMessage: call('deleteMessage'),
    clearConversation: call('clearConversation'),
    setOverrides: call('setOverrides'),
  }
}

export const soundSessionConversationStore = createStore(soundSessionConversationFile, 'Sound › Make')
export const soundLibraryConversationStore = createStore(soundLibraryConversationFile, 'Sound')

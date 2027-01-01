import type { SubjectKind } from '../../lib/agents/catalog'
import type { AgentConversation, AgentMemory, AgentMessage, AgentTurnRecord } from '../../lib/agents/types'
import type { AgentSessionOverrides } from '../../lib/agents/overrides'
import type { ImageJob } from '../../lib/image-runs/types'
import type { AgentServices } from './services'

/**
 * What an agent works on and where its conversation lives: a hero
 * (hero.json) or an image session (session.json). The session engine reaches
 * every subject through this adapter, so adding a subject kind means adding
 * one entry here.
 */
export type AgentSubject = { kind: SubjectKind; id: string }

/** A conversation document; `overrides` is the subject's own changes to its agent (lib/agents/overrides.ts), when it keeps some. */
export type SubjectDocument = AgentConversation & { name: string; overrides?: AgentSessionOverrides }

export type SubjectStore = {
  get(id: string): Promise<SubjectDocument | null>
  appendMessages(id: string, messages: AgentMessage[]): Promise<SubjectDocument>
  retryMessage(id: string, messageId: string, replacement: AgentMessage): Promise<SubjectDocument>
  finishMessage(id: string, messageId: string, outcome: { status: 'done' | 'failed'; error: string | null; turn?: AgentTurnRecord }): Promise<unknown>
  updateMessage(id: string, messageId: string, patch: Partial<Pick<AgentMessage, 'status' | 'error' | 'runId'>>): Promise<unknown>
  failPendingMessages(id: string, reason: string): Promise<unknown>
  setMemory(id: string, memory: AgentMemory): Promise<unknown>
  deleteMessage(id: string, messageId: string): Promise<unknown>
  /** Clear every message and the summary, except the request named by `keepMessageId`; the subject's other state stays. */
  clearConversation(id: string, keepMessageId: string | null): Promise<unknown>
  /** Saves the session's overrides whole (through the store's write queue); absent where the subject's document keeps none. */
  setOverrides?(id: string, overrides: AgentSessionOverrides): Promise<unknown>
}

export type SubjectAdapter = {
  kind: SubjectKind
  label: string
  store: SubjectStore
  /** Route that shows the subject (and its agent panel). */
  href: (id: string) => string
  /** The subject's ComfyUI run, live or last finished in this process. */
  job: (id: string) => Promise<ImageJob | null>
  /** Stop the subject's image run. */
  cancelWork: (id: string) => Promise<unknown>
  /** The user stopped the subject's agent: anything the subject keeps going by itself (a loop, its renders) stops too. */
  stopped?: (id: string) => Promise<unknown>
  listWork: () => readonly ImageJob[]
}

export function subjectAdapters(services: AgentServices): Record<SubjectKind, SubjectAdapter> {
  return services.subjects
}

/** A subject's session overrides as its own store holds them (`{}` when its document keeps none). */
export async function readSubjectOverrides(services: AgentServices, kind: SubjectKind, id: string): Promise<AgentSessionOverrides> {
  return (await services.subjects[kind]?.store.get(id))?.overrides ?? {}
}

/** Saves a subject's session overrides whole through its own store (its write queue and change events). */
export async function writeSubjectOverrides(services: AgentServices, kind: SubjectKind, id: string, next: AgentSessionOverrides): Promise<void> {
  const store = services.subjects[kind]?.store
  if (!store?.setOverrides) throw new Error(`This ${kind} keeps no session overrides.`)
  await store.setOverrides(id, next)
}

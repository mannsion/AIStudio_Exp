import * as v from 'valibot'
import { canonicalSettingsJson, isPlainRecord } from '../settings-engine/documents'
import type { PictureRef } from '../pictures/types'
import type { AgentAttachment } from './types'

export type AgentAttachmentContract = {
  kind: string
  parse: (value: unknown) => AgentAttachment
  /** Extract canonical wire fields from a client presentation item. */
  payload: (value: AgentAttachment) => AgentAttachment
  key: (value: AgentAttachment) => string
  /** The picture an attachment of this kind is (src/lib/pictures), when it is one: one chip and thumbnail for every kind. */
  picture?: (value: AgentAttachment) => PictureRef | null
}

export const agentAttachmentEnvelopeSchema = v.custom<AgentAttachment>((value) => {
  if (!isPlainRecord(value) || typeof value.kind !== 'string' || !value.kind) return false
  try { canonicalSettingsJson(value); return true } catch { return false }
}, 'Expected a serialized plugin attachment.')

export function createAgentAttachmentRegistry(contracts: readonly AgentAttachmentContract[]) {
  const byKind = new Map<string, AgentAttachmentContract>()
  for (const contract of contracts) {
    if (!contract.kind || byKind.has(contract.kind)) throw new Error('Attachment kinds must be unique.')
    byKind.set(contract.kind, contract)
  }
  function contract(value: AgentAttachment) {
    const registered = byKind.get(value.kind)
    if (!registered) throw new Error(`No installed plugin handles attachment kind "${value.kind}".`)
    return registered
  }
  function checked(kind: string, value: AgentAttachment) {
    const output = v.parse(agentAttachmentEnvelopeSchema, value)
    if (output.kind !== kind) throw new Error('An attachment adapter cannot change its registered kind.')
    return output
  }
  return {
    parse(value: unknown): AgentAttachment { const envelope = v.parse(agentAttachmentEnvelopeSchema, value); return checked(envelope.kind, contract(envelope).parse(envelope)) },
    stored(value: unknown): AgentAttachment {
      const envelope = v.parse(agentAttachmentEnvelopeSchema, value)
      // Removing a plugin cannot make the containing historical conversation unreadable.
      return checked(envelope.kind, byKind.get(envelope.kind)?.parse(envelope) ?? structuredClone(envelope))
    },
    payload(value: AgentAttachment) { return checked(value.kind, contract(value).payload(value)) },
    key(value: AgentAttachment) { return byKind.get(value.kind)?.key(value) ?? `${value.kind}:${canonicalSettingsJson(value)}` },
    /** The picture an attachment is, or null (another kind of attachment, an unknown kind, a malformed value). */
    picture(value: AgentAttachment): PictureRef | null {
      try { return byKind.get(value.kind)?.picture?.(value) ?? null } catch { return null }
    },
  }
}

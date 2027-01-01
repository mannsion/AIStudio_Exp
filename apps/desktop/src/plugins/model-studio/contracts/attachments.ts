import * as v from 'valibot'
import type { AgentAttachmentContract } from '~/lib/agents/attachments'
import type { AgentAttachment } from '~/lib/agents/types'
import { createCapability } from '~/lib/plugins/host/capabilities'

/** What the plugin's server gives its own attachment adapters: a render's words and picture (null when it is gone or unfinished). */
export type StudioServer = {
  describeRender(sessionId: string, renderId: string): Promise<string | null>
  readRenderImage(sessionId: string, renderId: string): Promise<Uint8Array | null>
}
/** The capability the attachment adapters run under (the plugin provides it to itself). */
export const studioServerCapability = createCapability<StudioServer>('model-studio')

/** A LoRA from the shelf, dropped into the composer: its loader name and hash. */
const loraSchema = v.strictObject({ kind: v.literal('forge-lora'), lora: v.pipe(v.string(), v.minLength(1), v.maxLength(512)), sha256: v.pipe(v.string(), v.maxLength(128)), name: v.pipe(v.string(), v.maxLength(400)) })
export type ForgeLoraAttachment = v.InferOutput<typeof loraSchema>
export const parseForgeLoraAttachment = (value: unknown): ForgeLoraAttachment => v.parse(loraSchema, value)
const loraPayload = (value: AgentAttachment) => parseForgeLoraAttachment({ kind: value.kind, lora: value.lora, sha256: value.sha256, name: value.name })
export function forgeLoraAttachmentKey(value: AgentAttachment) { const item = loraPayload(value); return `${item.kind}:${item.sha256 || item.lora}` }
export const forgeLoraAttachmentContract: AgentAttachmentContract = { kind: 'forge-lora', parse: parseForgeLoraAttachment, payload: loraPayload, key: forgeLoraAttachmentKey }

/** One render of a session, dragged from the renders column into the composer. */
const renderSchema = v.strictObject({ kind: v.literal('forge-render'), sessionId: v.pipe(v.string(), v.uuid()), renderId: v.pipe(v.string(), v.uuid()) })
export type ForgeRenderAttachment = v.InferOutput<typeof renderSchema>
export const parseForgeRenderAttachment = (value: unknown): ForgeRenderAttachment => v.parse(renderSchema, value)
const renderPayload = (value: AgentAttachment) => parseForgeRenderAttachment({ kind: value.kind, sessionId: value.sessionId, renderId: value.renderId })
export function forgeRenderAttachmentKey(value: AgentAttachment) { const item = renderPayload(value); return `${item.kind}:${item.sessionId}:${item.renderId}` }
export const forgeRenderAttachmentContract: AgentAttachmentContract = {
  kind: 'forge-render', parse: parseForgeRenderAttachment, payload: renderPayload, key: forgeRenderAttachmentKey,
  picture: (value) => { const item = renderPayload(value); return { source: 'forge-render', ref: `${item.sessionId}/${item.renderId}` } },
}

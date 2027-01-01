import * as v from 'valibot'
import { list, text } from '../validation/bounds'
import type { AgentSectionOverride } from './overrides'
import { AGENT_EFFORTS, AGENT_SPEEDS } from './tuning'

/** The bound on one section's name and document id (they are short paths, like `profiles/video-scripts`). */
const NAME_CHARS = 200

/** One rewritten section as a subject document stores it (`AgentSectionOverride` in ./overrides.ts). */
export function createAgentSectionOverrideSchema(textChars?: number) {
  return v.strictObject({
    doc: v.pipe(v.string(), v.minLength(1), v.maxLength(NAME_CHARS)),
    section: v.pipe(v.string(), v.minLength(1), v.maxLength(NAME_CHARS)),
    text: text(textChars),
    by: v.picklist(['user', 'agent']),
    why: v.optional(text(textChars)),
    at: v.pipe(v.number(), v.finite(), v.minValue(0)),
  })
}

/**
 * A session's overrides as a subject document stores them (`AgentSessionOverrides` in ./overrides.ts): the whole Instructions
 * (`systemPrompt`), the tools turned off or on (`tools`) and the rewritten sections (`sections`). `textChars` bounds the texts.
 */
export function createAgentSessionOverridesSchema(textChars?: number) {
  return v.strictObject({
    model: v.optional(v.strictObject({
      provider: v.pipe(v.string(), v.minLength(1), v.maxLength(NAME_CHARS)), model: v.pipe(v.string(), v.minLength(1), v.maxLength(NAME_CHARS * 2)),
      effort: v.optional(v.picklist(AGENT_EFFORTS)), speed: v.optional(v.picklist(AGENT_SPEEDS)),
    })),
    systemPrompt: v.optional(text(textChars)),
    tools: v.optional(v.record(v.pipe(v.string(), v.minLength(1)), v.boolean())),
    sections: v.optional(list(createAgentSectionOverrideSchema(textChars))),
  })
}

/** The rewritten sections as a document holds them, or null when one of them is not valid (a plain-value check, for domain code). */
export function parseAgentSectionOverrides(value: unknown, textChars?: number): AgentSectionOverride[] | null {
  const parsed = v.safeParse(v.array(createAgentSectionOverrideSchema(textChars)), value)
  return parsed.success ? parsed.output : null
}

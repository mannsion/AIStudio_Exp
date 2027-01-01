export type ConductorPolicy = {
  queue: { retentionMs: number; maxFinished: number; sseHeartbeatMs: number; snapshotDebounceMs: number }
  relay: { errorSnippetChars: number; jsonUsageChars: number; sseLineChars: number; upstreamTimeoutMs: number }
  agents: {
    fallbackContextWindow: number; maxFinished: number; toolCallsPerRun: number; maxAttempts: number; timeoutMs: number; compaction: { enabled: boolean; reserveTokens: number; keepRecentTokens: number }
    toolBudgetMessage: string
    definitions: Record<string, { instructions: string; contextHeading: string }>
  }
  browserTools: {
    instructions: string; activityChars: number; queryChars: number; urlChars: number; readMinChars: number
    readMaxChars: number; findChars: number; typeChars: number; findPreviewChars: number; requestTimeoutMs: number; closeTimeoutMs: number
    descriptions: Record<string, string>
  }
}

function object(value: unknown, field: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${field} must be an object.`)
  return value as Record<string, unknown>
}

function fields(value: unknown, expected: readonly string[], field: string): Record<string, unknown> {
  const record = object(value, field)
  if (Object.keys(record).sort().join() !== [...expected].sort().join()) throw new Error(`${field} has missing or unknown fields.`)
  return record
}

function numbers(value: unknown, names: readonly string[], field: string, zero: readonly string[] = []): Record<string, number> {
  const record = fields(value, names, field)
  for (const name of names) {
    const item = record[name]
    if (typeof item !== 'number' || !Number.isSafeInteger(item) || (zero.includes(name) ? item < 0 : item <= 0)) throw new Error(`${field}.${name} must be ${zero.includes(name) ? 'a nonnegative' : 'a positive'} integer.`)
  }
  return record as Record<string, number>
}

function text(value: unknown, field: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new Error(`${field} must contain text.`)
  return value
}

/** Dependency-free contract shared by the desktop and Conductor; no service or filesystem imports. */
export function parseConductorPolicy(value: unknown): ConductorPolicy {
  const input = fields(value, ['queue', 'relay', 'agents', 'browserTools'], 'Conductor policy')
  const queue = numbers(input.queue, ['retentionMs', 'maxFinished', 'sseHeartbeatMs', 'snapshotDebounceMs'], 'queue', ['snapshotDebounceMs']) as ConductorPolicy['queue']
  const relay = numbers(input.relay, ['errorSnippetChars', 'jsonUsageChars', 'sseLineChars', 'upstreamTimeoutMs'], 'relay', ['upstreamTimeoutMs']) as ConductorPolicy['relay']
  const agentInput = fields(input.agents, ['fallbackContextWindow', 'maxFinished', 'toolCallsPerRun', 'maxAttempts', 'timeoutMs', 'compaction', 'toolBudgetMessage', 'definitions'], 'agents')
  const { toolBudgetMessage, definitions, compaction, ...agentNumbers } = agentInput
  const compactionInput = fields(compaction, ['enabled', 'reserveTokens', 'keepRecentTokens'], 'agents.compaction')
  if (typeof compactionInput.enabled !== 'boolean') throw new Error('agents.compaction.enabled must be a boolean.')
  const { enabled, ...compactionNumbers } = compactionInput
  const compactionLimits = numbers(compactionNumbers, ['reserveTokens', 'keepRecentTokens'], 'agents.compaction')
  const agentLimits = numbers(agentNumbers, ['fallbackContextWindow', 'maxFinished', 'toolCallsPerRun', 'maxAttempts', 'timeoutMs'], 'agents')
  const parsedDefinitions: ConductorPolicy['agents']['definitions'] = Object.create(null)
  for (const [id, entry] of Object.entries(object(definitions, 'agents.definitions'))) {
    if (!/^[a-z][a-z0-9-]*$/.test(id) || ['constructor', 'prototype'].includes(id)) throw new Error('Invalid Conductor agent identifier.')
    const definition = fields(entry, ['instructions', 'contextHeading'], `agents.definitions.${id}`)
    parsedDefinitions[id] = { instructions: text(definition.instructions, `agents.definitions.${id}.instructions`), contextHeading: text(definition.contextHeading, `agents.definitions.${id}.contextHeading`) }
  }
  if (!Object.keys(parsedDefinitions).length) throw new Error('Conductor requires at least one agent policy definition.')
  const browserInput = fields(input.browserTools, ['instructions', 'activityChars', 'queryChars', 'urlChars', 'readMinChars', 'readMaxChars', 'findChars', 'typeChars', 'findPreviewChars', 'requestTimeoutMs', 'closeTimeoutMs', 'descriptions'], 'browserTools')
  const { instructions, descriptions, ...browserNumbers } = browserInput
  const browserLimits = numbers(browserNumbers, ['activityChars', 'queryChars', 'urlChars', 'readMinChars', 'readMaxChars', 'findChars', 'typeChars', 'findPreviewChars', 'requestTimeoutMs', 'closeTimeoutMs'], 'browserTools', ['requestTimeoutMs'])
  if (browserLimits.readMinChars > browserLimits.readMaxChars) throw new Error('Conductor browser read bounds are inconsistent.')
  const descriptionInput = fields(descriptions, ['web_search', 'open_page', 'read_page', 'find_in_page', 'click', 'type_text', 'go_back'], 'browserTools.descriptions')
  const parsedDescriptions = Object.fromEntries(Object.entries(descriptionInput).map(([id, description]) => [id, text(description, `browserTools.descriptions.${id}`)]))
  return {
    queue, relay,
    agents: { ...agentLimits, compaction: { enabled, ...compactionLimits }, toolBudgetMessage: text(toolBudgetMessage, 'agents.toolBudgetMessage'), definitions: parsedDefinitions } as ConductorPolicy['agents'],
    browserTools: { ...browserLimits, instructions: text(instructions, 'browserTools.instructions'), descriptions: parsedDescriptions } as ConductorPolicy['browserTools'],
  }
}

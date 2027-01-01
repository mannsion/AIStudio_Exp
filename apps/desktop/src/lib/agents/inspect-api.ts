import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'

/**
 * `/inspect`: the agent's system prompt (shipped and this session's `/sysprompt` override), its current State,
 * every tool it has this session (its toolset, whether `/tools` locked it on, whether it is enabled) and the
 * agent docs behind them. Read-only; the tool provider assembles it as a turn does.
 */
export type { AgentInspection } from '~/server/agents/provider'

async function target() {
  const { readRuntimeConfiguration } = await import('~/server/policies/configuration')
  const { catalog, policies } = await readRuntimeConfiguration()
  return v.strictObject({ profileId: v.picklist(catalog.agentProfiles.map((profile) => profile.id)), subjectId: v.pipe(v.string(), v.minLength(1), v.maxLength(policies.validation.identifierChars)) })
}

export const agentInspector = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string }) => v.parse(await target(), value))
  .handler(async ({ data }) => {
    const { agentToolProvider } = await import('~/server/agents/sessions')
    return await agentToolProvider.inspect(data.profileId, data.subjectId)
  })

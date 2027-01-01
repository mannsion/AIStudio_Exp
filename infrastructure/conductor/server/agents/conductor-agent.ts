import { useInitialData, useModel } from '@flue/runtime'
import { activeRuns, type ProxyToolset, type RunContext } from './runs.ts'

/** One executable Flue component for all configured Conductor agent definitions. */
export function ConductorAgent({ id }: { id: string }) {
  const config = useInitialData() as { model: string; instructions: string; compaction: RunContext['policy']['agents']['compaction'] } | undefined
  if (!config) throw new Error('Conductor run configuration is missing.')
  const run = activeRuns.get(id)
  useModel(config.model, { compaction: config.compaction.enabled ? { reserveTokens: config.compaction.reserveTokens, keepRecentTokens: config.compaction.keepRecentTokens } : false })
  // Flue renders once more after a run has ended; there are no tools to offer then.
  if (run) for (const toolset of run.toolsets) toolset.register(run)
  return config.instructions
}

ConductorAgent.agentName = 'conductor-run'
ConductorAgent.durability = {} as { maxAttempts: number; timeoutMs: number }

/** Compose the configured agent and enabled toolset instructions for one run. */
export function agentInstructions(context: string | undefined, toolsets: ProxyToolset[], run: RunContext): string {
  const definition = run.policy.agents.definitions[run.agent]
  if (!definition) throw new Error(`Missing instructions for Conductor agent "${run.agent}".`)
  const rules = toolsets.map((toolset) => toolset.instructions(run))
  return [definition.instructions, ...rules, ...(context ? [`${definition.contextHeading}\n${context}`] : [])].join('\n\n')
}

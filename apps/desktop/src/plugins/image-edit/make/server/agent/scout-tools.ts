import { engineRegistry } from '~/lib/engines'
import { engineLines, lineById, lineId, lineTitle } from '~/lib/image-inference/lines'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { createModelScout, ScoutRefusal, SCOUT, SCOUT_AUTHOR, type ScoutLine } from '~/server/model-scout'
import { refreshTurnInference, turnInference } from './engine-tools'

/**
 * The image agent's model scout (src/server/model-scout/tools.ts, shared with the forge agent): a subagent of its turn that
 * researches models and LoRAs for the engine the session runs on. This file gives it that engine and its preset line; its tools are offered by the `image-session` toolset's catalog entry.
 */

export { SCOUT, SCOUT_AUTHOR }

/** The scout's line: the engine in effect and the preset line it makes up, else the engine alone. */
async function sessionLine(context: ToolsetContext): Promise<ScoutLine> {
  const active = turnInference(context).get()
  const engine = engineRegistry(context.catalog).image.find((item) => item.id === active.engine)
  if (!engine) throw new ScoutRefusal(`${active.engine} is not an image engine.`)
  const lines = engineLines(context.docs.prompting)
  const line = lineById(lines, lineId(active.engine, active.preset.id)) ?? null
  return { engine, line, lines, title: line ? lineTitle(lines, line.id) : engine.label }
}

const scout = createModelScout({
  toolset: 'image-session',
  line: sessionLine,
  active: (context) => turnInference(context).get(),
  refresh: (context) => refreshTurnInference(context),
})

export const scouting = scout.scouting
export const registerScoutTools = scout.register
export const scoutSubagents = scout.subagents

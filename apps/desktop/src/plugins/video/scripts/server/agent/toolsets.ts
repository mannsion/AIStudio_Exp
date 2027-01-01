import type { Toolset } from '~/server/agents/toolsets/types'
import { generationGuide } from '~/lib/image-inference/instructions'
import type { ScriptsToolset } from '../../contracts/targets'
import { registerCore } from './core-tools'
import { driveToolset } from './drive-tools'
import { BRACES } from './kit'
import { registerMake } from './make-tools'
import { registerShots } from './shot-tools'
import { registerStory } from './story-tools'
import { registerWorld } from './world-tools'

/**
 * Video › Scripts' toolsets (agent docs toolsets/video-scripts-*; the catalog decides which tools each offers). Every toolset's
 * instructions render the same on every turn, whatever the page shows: Bit's tools do not follow the focus, so nothing he is told
 * about them changes between turns. There are no subagents: Bit is the script's writer, building it one piece at a time from his plan and notes, with the whole script in his State.
 */

const area = (id: ScriptsToolset, register: Toolset['register']): Toolset => ({
  id,
  register,
  // the make toolset carries the edit engine's guide (rules, model page, LoRA pages, sizes), the one Bit writes every caption by
  instructions: (context) => context.docs.render(`toolsets/${id}`, 'Instructions', {
    ...BRACES, ...id === 'video-scripts-make' ? { generation: context.imageInference ? generationGuide(context.imageInference, context.docs) : '' } : {},
  }),
})

export const scriptsToolsets: Toolset[] = [
  area('video-scripts-core', registerCore),
  area('video-scripts-story', registerStory),
  area('video-scripts-world', registerWorld),
  area('video-scripts-shots', registerShots),
  area('video-scripts-make', registerMake),
  driveToolset,
]

import type { AgentPanelCommand } from '~/components/agent-chat/agent-panel'

/**
 * /learn <skill>: prefills the composer with a learn request the user can tune (target score, mode) before sending,
 * rather than running anything itself. Bare "/learn" prefills a template to fill in.
 */
export const learnCommand: AgentPanelCommand = {
  name: 'learn',
  description: 'Prefill a request to learn a skill, e.g. "/learn realistic skin"',
  run: (args) => {
    const skill = args.trim()
    return { prefill: skill ? `Learn how to make ${skill}, target 8.` : 'Learn how to make <skill>, target 8.' }
  },
}

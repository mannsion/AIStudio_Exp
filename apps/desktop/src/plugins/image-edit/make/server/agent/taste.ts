import type { AppPolicies } from '~/lib/policies/schema'
import type { SessionTaste, TasteItem } from '~/plugins/image-edit/make/contracts/types'

/**
 * The user's taste from gallery reviews (Keep/Yeet) as the agent and the rater read it: how many images they kept and
 * yeeted, how each setup fared with them (most kept first), and the newest kept and yeeted images with their prompts. The
 * lists are what the State shows (the newest `agents.recentImages / 2` of each); the session keeps every review.
 */
export function describeTaste(taste: SessionTaste | undefined, policies: AppPolicies): string | null {
  if (!taste || (!taste.kept.length && !taste.yeeted.length)) return null
  const shown = Math.max(1, Math.ceil(policies.agents.recentImages / 2))
  const chars = policies.agents.recentImagePromptChars
  const tally = new Map<string, { kept: number; yeeted: number }>()
  for (const [items, side] of [[taste.kept, 'kept'], [taste.yeeted, 'yeeted']] as const) {
    for (const item of items) {
      const entry = tally.get(item.setup) ?? { kept: 0, yeeted: 0 }
      entry[side]++
      tally.set(item.setup, entry)
    }
  }
  const setups = [...tally.entries()]
    .sort((a, b) => (b[1].kept - b[1].yeeted) - (a[1].kept - a[1].yeeted) || b[1].kept - a[1].kept)
    .map(([setup, count]) => `${setup}: kept ${count.kept}, yeeted ${count.yeeted}`)
  const line = (item: TasteItem) => {
    const prompt = item.prompt.length > chars ? `${item.prompt.slice(0, chars - 1)}…` : item.prompt
    return `- "${item.label}"${item.score !== null ? ` (rated ${item.score})` : ''}: ${prompt}`
  }
  return [
    `Kept ${taste.kept.length}, yeeted ${taste.yeeted.length} over ${taste.reviews} ${taste.reviews === 1 ? 'review' : 'reviews'}.`,
    `By setup: ${setups.join(' · ')}.`,
    ...(taste.kept.length ? ['Kept (newest first):', ...taste.kept.slice(-shown).reverse().map(line)] : []),
    ...(taste.yeeted.length ? ['Yeeted (newest first):', ...taste.yeeted.slice(-shown).reverse().map(line)] : []),
  ].join('\n')
}

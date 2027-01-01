/**
 * Variety for image batches: aspects and their options come from the agent doc
 * (`## Variety` in toolsets/image-session: `- aspect: option | option | …`).
 * Each image draws one option per aspect at random, without repeating an
 * option until that aspect's options run out, so a batch spreads across them.
 */
export type Variety = Map<string, string[]>

export function parseVariety(fields: readonly (readonly [string, string])[]): Variety {
  return new Map(fields.map(([aspect, options]) => [aspect.trim(), options.split('|').map((option) => option.trim()).filter(Boolean)] as const).filter(([, options]) => options.length))
}

export function createDice(variety: Variety, aspects: readonly string[] | null, random: () => number = Math.random) {
  const chosen = [...variety.keys()].filter((aspect) => !aspects?.length || aspects.includes(aspect))
  const bags = new Map<string, string[]>()
  return (): Record<string, string> => Object.fromEntries(chosen.map((aspect) => {
    let bag = bags.get(aspect)
    if (!bag?.length) bags.set(aspect, bag = [...variety.get(aspect)!])
    return [aspect, bag.splice(Math.floor(random() * bag.length), 1)[0]]
  }))
}

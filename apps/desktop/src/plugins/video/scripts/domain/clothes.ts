import type { Framing } from '../contracts/types'

/**
 * Words about clothes, shared by the tools that read Bit's events and the checks that answer him: a look named with a clothes word is
 * an outfit of its own; an action's words that say a garment comes off (or goes on) are its take-off (or put-on); words that say
 * someone is naked while the state still dresses them are a mismatch the pictures would show.
 */

/** Words that name clothes. */
export const CLOTHES = /\b(dress|gown|bra|bras|bralette|panty|panties|knickers|thong|lingerie|stockings?|tights|heels|shoes?|boots?|sneakers|trainers|sandals|slippers|socks?|suit|tux|tuxedo|jacket|blazer|coat|shirt|blouse|top|tee|t-shirt|sweater|jumper|hoodie|cardigan|vest|waistcoat|tie|bow tie|trousers|pants|jeans|shorts|skirt|boxers|briefs|underwear|robe|bathrobe|dressing gown|pyjamas|pajamas|nightgown|nightie|uniform|apron|overalls|fleece|scarf|gloves|hat|cap|belt|swimsuit|bikini|corset|garter|garters|slip|leggings|outfit|costume|clothes|veil|cufflinks|necklace|earrings)\b/i
export const isClothing = (label: string) => CLOTHES.test(label)

/** Words that say something comes off. */
export const OFF_WORDS = /\b(off|down|(eas|lift|slid|pull|draw|tak|work|peel|tug|wrest)\w* [^.;,]{0,40}?\b(away|free|loose|clear)|undo(es)?|undid|unbutton\w*|unzip\w*|unclasp\w*|unclip\w*|unsnap\w*|unfasten\w*|unhook\w*|unbuckle\w*|unlace\w*|unlock\w*|unties?|untied|remov\w*|undress\w*|strip\w*|peel\w*|shed\w*|drops?|falls?|fell|lets? (it |them )?fall|steps? out of|over (her|his|their) heads?)\b/i
/** Words that say something goes on. */
export const ON_WORDS = /\b(puts? (it |them )?on|pulls? (it |them )?on|slips? (it |them )?on|slips? into|dress(es)? in|gets? into|buttons? (it |them )?up|zips? (it |them )?up|ties? (it|the|his|her))\b/i
/** Words that say someone is naked. */
export const BARE_WORDS = /\b(naked|nude|topless|undressed|stark|nothing (else|on)|bare (skin|body|bodies|breasts?|chest|back|bottom|hips|legs|now)|(stands?|standing|sits?|sitting|lies|lying|kneels?|kneeling|is|now|left|stays?) bare)\b/i

/** Whether an action's words take clothes off: a clothes word and an off word, or a word for naked. */
export const undressingIn = (text: string) => (CLOTHES.test(text) && OFF_WORDS.test(text)) || BARE_WORDS.test(text)

/** Words of an outfit's name that do not say which it is; its last word says what it is ("dress"), its longer words which ("emerald"). */
const OUTFIT_SKIP = new Set(['the', 'a', 'an', 'and', 'with', 'her', 'his', 'their', 'of', 'in', 'on', 'pair', 'set', 'plain', 'black', 'white', 'dark', 'light', 'grey', 'gray'])

/**
 * The outfits an action's words name: an outfit counts only when its last word (what it is: "helmet", "boots"; a plural or a
 * possessive too) is in the words, so "the blue bicycle" never names "Tomas's blue bicycle helmet". Among outfits of the same kind the
 * one whose other words are named too wins ("the steel belt" is never the steel bra), and when two fit as well, neither counts.
 */
export function garmentsNamed<T extends { name: string }>(words: string, outfits: readonly T[]): T[] {
  const text = ` ${words.toLowerCase().replace(/[’']s\b/g, '').replace(/[^a-z0-9\s-]+/g, ' ')} `
  const has = (word: string) => text.includes(` ${word} `) || text.includes(` ${word}s `) || text.includes(` ${word}es `)
  const scored = outfits.map((outfit) => {
    const parts = outfit.name.toLowerCase().replace(/^[^'’]*['’]s\s+/, '').split(/[\s-]+/).filter((part) => part && !OUTFIT_SKIP.has(part))
    const head = parts.at(-1) ?? ''
    const score = head && has(head) ? 2 + parts.slice(0, -1).filter((part) => part.length >= 5 && has(part)).length : 0
    return { outfit, head, score }
  }).filter((one) => one.score > 0)
  return scored.filter((one) => !scored.some((other) => other !== one && other.head === one.head && other.score >= one.score)).map((one) => one.outfit)
}

/** The last word of an outfit's name: what it is ("helmet"). */
const headOf = (name: string) => name.toLowerCase().replace(/^[^'’]*['’]s\s+/, '').split(/[\s-]+/).filter((part) => part && !OUTFIT_SKIP.has(part)).at(-1) ?? ''
const escapeWord = (word: string) => word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

const DET = String.raw`(?:(?:his|her|their|its|the|a|an|this|that|[\w-]+['’]s)\s+)?`
const MODS = String.raw`(?:[\w-]+\s+){0,4}?`
const OFF_VERB = String.raw`(?:takes?|took|taking|pulls?|pulled|pulling|slips?|slipped|slipping|peels?|peeled|peeling|shrugs?|shrugged|kicks?|kicked|strips?|stripped|tugs?|tugged|eases?|eased|easing|lifts?|lifted|lifting|slides?|slid|sliding|draws?|drew|works?|worked|wrestles?|wrests?|yanks?|yanked|drags?|dragged)`
const REMOVE_VERB = String.raw`(?:removes?|removed|removing|unzips?|unzipped|unbuttons?|unbuttoned|unclips?|unclipped|unbuckles?|unbuckled|unfastens?|unfastened|unties?|untied|unlaces?|unlaced|unhooks?|unhooked|undoes|undid|sheds?)`
const AWAY = String.raw`(?:off|away|free|loose|clear|down|over\s+(?:his|her|their)\s+heads?)`
const ON_VERB = String.raw`(?:puts?|putting|pulls?|pulled|slips?|slipped|tugs?|tugged|draws?|drew|throws?|threw|eases?|eased)`

/** The phrases that say a garment comes off (or goes on) in the words: `H` is the garment, or "it"/"them" for one named in the sentence. */
function changePatterns(head: string, way: 'off' | 'on', own: readonly string[] = []): RegExp[] {
  const word = `${escapeWord(head)}(?:e?s)?(?:['’]s)?`
  // in an object slot the garment may be "it"/"them" or one of its own longer words ("eases the steel away" of the steel belt),
  // since its name is said in the same sentence
  const named = String.raw`(?:${[word, ...own.map(escapeWord), 'it', 'them'].join('|')})`
  return (way === 'off'
    ? [
      String.raw`\b${OFF_VERB}\s+off\s+${DET}${MODS}${named}\b`,
      String.raw`\b${REMOVE_VERB}\s+${DET}${MODS}${named}\b`,
      String.raw`\bsteps?\s+out\s+of\s+${DET}${MODS}${named}\b`,
      String.raw`\b${OFF_VERB}\s+${DET}${MODS}${named}\s+(?:[\w-]+\s+){0,3}?${AWAY}\b`,
      String.raw`\b${word}\s+(?:comes?|came|slides?|slid|falls?|fell|drops?|dropped|slips?|slipped)\b`,
    ]
    : [
      String.raw`\b${ON_VERB}\s+on\s+${DET}${MODS}${named}\b`,
      String.raw`\b${ON_VERB}\s+${DET}${MODS}${named}\s+(?:back\s+)?on\b`,
      String.raw`\b(?:slips?|slipped|steps?|stepped|gets?|got|climbs?|climbed|wriggles?|wriggled)\s+(?:back\s+)?into\s+${DET}${MODS}${named}\b`,
      String.raw`\b(?:dons?|donned|dresses?\s+in)\s+${DET}${MODS}${named}\b`,
    ]).map((pattern) => new RegExp(pattern, 'i'))
}

/**
 * The outfits an action's free words take off (`off`) or put on (`on`): the outfit is named (its last word) and the change is said of
 * it in the same sentence, by a verb that governs it ("pulls off his helmet", "unzips her coverall", "steps out of it", "slides his
 * jacket off") or with it as the subject ("the helmet comes off"). A bare "off", "down" or "drops" elsewhere ("pushes off the kerb",
 * "drops them to his sides") never does.
 */
export function garmentsChanging<T extends { name: string }>(words: string, outfits: readonly T[], way: 'off' | 'on'): T[] {
  const sentences = words.split(/(?<=[.;!?])\s+/)
  const named = garmentsNamed(words, outfits)
  return named.filter((outfit) => {
    const head = headOf(outfit.name)
    if (!head) return false
    const own = outfit.name.toLowerCase().replace(/^[^'’]*['’]s\s+/, '').split(/[\s-]+/).filter((part) => part.length >= 5 && part !== head && !OUTFIT_SKIP.has(part))
    return sentences.some((one) => garmentsNamed(one, [outfit]).length > 0 && changePatterns(head, way, own).some((pattern) => pattern.test(one)))
  })
}

/**
 * Where a garment sits, read from its name: an under-layer (top, bottom or both), the feet, the legs, the lower body, the upper body,
 * both, or anything else (a tie, a necklace, a hat). The first match wins, so a "dress shirt" is a top and "suit trousers" are lower.
 */
export type GarmentPlace = 'under-top' | 'under-bottom' | 'under-both' | 'feet' | 'legs' | 'lower' | 'top' | 'both' | 'other'

const PLACES: readonly (readonly [GarmentPlace, RegExp])[] = [
  ['under-top', /\b(bras?|bralettes?|undershirt|singlet)\b/i],
  ['under-bottom', /\b(panty|panties|knickers|thongs?|g-string|boxers|briefs|underpants|underwear|y-fronts)\b/i],
  ['under-both', /\b(lingerie|basque)\b/i],
  ['feet', /\b(heels|stilettos|pumps|shoes?|boots?|sneakers|trainers|sandals|slippers|loafers|flip-?flops|socks?)\b/i],
  ['legs', /\b(stockings?|tights|pantyhose|hold-?ups|garters?)\b/i],
  ['lower', /\b(trousers|pants|jeans|shorts|skirts?|slacks|chinos|joggers|leggings|belt)\b/i],
  ['top', /\b(shirts?|blouse|top|tee|t-shirt|tank|camisole|cami|sweater|jumper|hoodie|cardigan|jacket|blazer|coat|waistcoat|vest|polo)\b/i],
  ['both', /\b(dress|gown|robe|bathrobe|nightgown|nightdress|nightie|kimono|overalls|jumpsuit|suit|tux|tuxedo|uniform|pyjamas|pajamas|onesie|costume|sari)\b/i],
]

export const garmentPlace = (name: string): GarmentPlace => PLACES.find(([, words]) => words.test(name))?.[0] ?? 'other'

/** What a framing leaves out of the picture: a close shot shows the upper body only, a medium one nothing below the waist. */
const OUT_OF_FRAME: Partial<Record<Framing, ReadonlySet<GarmentPlace>>> = {
  'extreme-close': new Set(['feet', 'legs', 'lower', 'under-bottom']),
  close: new Set(['feet', 'legs', 'lower', 'under-bottom']),
  medium: new Set(['feet', 'legs']),
}

/**
 * The garments a picture shows of what someone wears, by their names: an under-layer stays unsaid under a cover worn over it (a cover
 * counts only while it is still worn `later`, at a video's end, so what a shot uncovers is said), and a framing leaves out what is
 * below its edge. `keep` is always shown (the garments a shot's own events name). Named, an unseen garment makes a video model move
 * the camera to show it.
 */
export function shownGarments<T>(worn: readonly T[], nameOf: (garment: T) => string, options: { framing?: Framing; later?: readonly T[]; keep?: readonly T[] } = {}): T[] {
  const place = (garment: T) => garmentPlace(nameOf(garment))
  const covers = (options.later ? worn.filter((garment) => options.later!.includes(garment)) : worn).map(place)
  const top = covers.some((one) => one === 'top' || one === 'both')
  const bottom = covers.some((one) => one === 'lower' || one === 'both')
  const outside = options.framing ? OUT_OF_FRAME[options.framing] : undefined
  const hidden = (one: GarmentPlace) =>
    (one === 'under-top' && top) || (one === 'under-bottom' && bottom) || (one === 'under-both' && top && bottom) || !!outside?.has(one)
  return worn.filter((garment) => options.keep?.includes(garment) || !hidden(place(garment)))
}

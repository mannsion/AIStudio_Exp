import { CLOTHES, garmentPlace, garmentsChanging, garmentsNamed, ON_WORDS, type GarmentPlace } from '../../scripts/domain/clothes'
import type { H3Speaker } from '~/lib/video/types'
import type { ScratchScript, ScriptCast, ScriptRow, WardrobeChange } from '../contracts/types'
import { sentencesOf } from './story'

/**
 * What everyone in a Scratch script wears (contracts/types.ts `ScriptCast.wears`, `ScriptRow.wardrobe`): the cast says what each
 * person wears when the story starts, and a row's wardrobe the changes that happen in it, each told by an action of that row (a
 * row that opens a new scene may change clothes between scenes with no action shown). Code works out what each person wears at
 * every row's start and end, checks the words against it, writes it for H3, and holds the adult rule: nothing covering the chest
 * or the hips only for someone the cast states is 18 or over, while the workspace allows adult content. Pure; the word rules are
 * Video › Scripts' (scripts/domain/clothes.ts).
 */

/** What each person wears, by cast id: their garments in order, or null when their clothes are not on record. */
export type Worn = ReadonlyMap<string, readonly string[] | null>

/** Where every row of a script stands: what everyone wears as it opens and as it ends, and its changes before its opening (between scenes) and during it. */
export type RowWardrobe = { opening: Worn; end: Worn; before: WardrobeChange[]; during: WardrobeChange[]; scene: boolean }

const norm = (text: string) => text.toLowerCase().replace(/[^a-z0-9]+/g, '')
const clip = (text: string, length = 90) => text.length > length ? `${text.slice(0, length - 1)}…` : text
const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
const named = (names: readonly string[]) => names.map((name) => ({ name }))

/** Whether a script row starts a scene: row 1, or a row marked as a new scene. */
export const startsScene = (row: Pick<ScriptRow, 'newScene'>, index: number) => index === 0 || row.newScene === true

/** The cast id a name or id means, or null. */
export function castIdOf(cast: readonly ScriptCast[], who: string): string | null {
  const wanted = norm(who)
  if (!wanted) return null
  return cast.find((voice) => norm(voice.id) === wanted || (voice.name.trim() && norm(voice.name) === wanted))?.id
    ?? cast.find((voice) => voice.name.trim() && norm(voice.name.trim().split(/\s+/)[0]!) === wanted)?.id ?? null
}

const nameOf = (cast: readonly ScriptCast[], id: string) => cast.find((voice) => voice.id === id)?.name.trim() || id

/** Whether a text names a cast member: their full name, or their first name. */
function namesPerson(text: string, voice: ScriptCast): boolean {
  const name = voice.name.trim()
  if (!name) return new RegExp(`\\b${escapeRegExp(voice.id)}\\b`).test(text)
  const first = name.split(/\s+/)[0]!
  return new RegExp(`\\b${escapeRegExp(name)}\\b`, 'i').test(text) || (first.length >= 3 && new RegExp(`\\b${escapeRegExp(first)}\\b`, 'i').test(text))
}

/** The garment of `worn` an item of a change names (by its head noun, as Scripts' `garmentsNamed` reads it), or null. */
const garmentOf = (item: string, worn: readonly string[]) => garmentsNamed(item, named(worn))[0]?.name ?? null
/** Whether a text names a garment (its head noun). */
const namesGarment = (text: string, garment: string) => garmentsNamed(text, [{ name: garment }]).length > 0

/** The items a change takes off and puts on, trimmed. */
const itemsOf = (change: WardrobeChange) => [...change.off, ...change.on].map((item) => item.trim()).filter(Boolean)

/** The action texts of a row that tell a garment of a change: they name the person and the garment. */
function tells(row: ScriptRow, voice: ScriptCast | undefined, item: string): boolean {
  if (!voice) return false
  return row.events.some((event) => event.kind === 'action' && namesPerson(event.text, voice) && namesGarment(event.text, item))
}

/** A change's garments that no action of its row tells. */
const untold = (row: ScriptRow, cast: readonly ScriptCast[], change: WardrobeChange) => {
  const id = castIdOf(cast, change.who)
  const voice = cast.find((item) => item.id === id)
  return itemsOf(change).filter((item) => !tells(row, voice, item))
}

/** Changes applied to what everyone wears: what comes off goes (by head noun), what goes on is added. */
function applied(worn: Worn, changes: readonly WardrobeChange[], cast: readonly ScriptCast[]): Worn {
  const next = new Map(worn)
  for (const change of changes) {
    const id = castIdOf(cast, change.who)
    // nobody of the cast, or clothes not on record: nothing to follow
    const list = id ? next.get(id) : null
    if (!id || !list) continue
    let after = [...list]
    for (const item of change.off) {
      const garment = garmentOf(item, after)
      if (garment) after = after.filter((one) => one !== garment)
    }
    for (const item of change.on.map((one) => one.trim()).filter(Boolean)) if (!garmentOf(item, after)) after.push(item)
    next.set(id, after)
  }
  return next
}

/** What everyone wears when the story starts: each cast member's `wears`, or null when it is not stated. */
export const startWorn = (cast: readonly ScriptCast[]): Worn => new Map(cast.map((voice) => [voice.id, voice.wears ? voice.wears.map((item) => item.trim()).filter(Boolean) : null]))

/**
 * Every row's wardrobe, in order: a kept row or a row not written yet changes nothing; a written row's changes happen in it,
 * except on a row that opens a new scene, where a change no action tells happened between the scenes (before its opening).
 */
export function wardrobeRows(script: Pick<ScratchScript, 'cast' | 'rows'>): RowWardrobe[] {
  const out: RowWardrobe[] = []
  let worn = startWorn(script.cast)
  for (const [index, row] of script.rows.entries()) {
    const scene = startsScene(row, index)
    const changes = !row.keep && row.written ? row.wardrobe ?? [] : []
    const before = scene ? changes.filter((change) => untold(row, script.cast, change).length === itemsOf(change).length) : []
    const during = changes.filter((change) => !before.includes(change))
    const opening = applied(worn, before, script.cast)
    const end = applied(opening, during, script.cast)
    out.push({ opening, end, before, during, scene })
    worn = end
  }
  return out
}

/** Garments read with an article: "a green apron", "black jeans". */
function withArticle(item: string): string {
  if (/^(?:a|an|the|his|her|their|my|one|two|pair|some)\b/i.test(item) || /s$/i.test(item.trim())) return item
  return `${/^[aeiou]/i.test(item) ? 'an' : 'a'} ${item}`
}
const listWords = (items: readonly string[]) => items.length <= 1 ? items.map(withArticle).join('') : `${items.slice(0, -1).map(withArticle).join(', ')} and ${withArticle(items.at(-1)!)}`

const sameList = (a: readonly string[] | null | undefined, b: readonly string[] | null | undefined) => (a ?? []).length === (b ?? []).length && (a ?? []).every((item) => (b ?? []).includes(item))

/** Who of the cast a row has in frame, by id. */
const inFrame = (row: ScriptRow, cast: readonly ScriptCast[]) => [...new Set(row.inFrame.map((who) => castIdOf(cast, who)).filter((id): id is string => id !== null))]

/**
 * The words H3 gets about clothes for a row, written from the record, never retelling an action: a row that opens a scene says
 * what each person in frame wears; a later row of a scene where someone's clothes changed says what they wear now, and where a
 * garment that came off lies when the row that took it off said so. Null when there is nothing to say.
 */
export function dressWords(script: Pick<ScratchScript, 'cast' | 'rows'>, index: number, rows: readonly RowWardrobe[] = wardrobeRows(script)): string | null {
  const row = script.rows[index]
  const here = rows[index]
  if (!row || !here) return null
  const people = inFrame(row, script.cast)
  if (here.scene) {
    const sentences = people.flatMap((id) => {
      const list = here.opening.get(id)
      return list ? [`${nameOf(script.cast, id)} wears ${list.length ? listWords(list) : 'nothing'}.`] : []
    })
    return sentences.join(' ') || null
  }
  // the scene's start: the latest row at or above this one that opens a scene
  let start = index
  while (start > 0 && !rows[start]!.scene) start--
  const opened = rows[start]!.opening
  const sentences = people.flatMap((id) => {
    const now = here.opening.get(id)
    if (!now || sameList(now, opened.get(id))) return []
    // where each garment that came off in this scene lies, as the latest change that took it off said
    const lies: string[] = []
    for (let at = start; at < index; at++) {
      for (const change of [...rows[at]!.before, ...rows[at]!.during]) {
        if (castIdOf(script.cast, change.who) !== id || !change.where?.trim()) continue
        for (const item of change.off) if (!garmentOf(item, now)) lies.push(`the ${item.trim()} lies ${change.where.trim()}`)
      }
    }
    return [`${nameOf(script.cast, id)} now wears ${now.length ? listWords(now) : 'nothing'}${lies.length ? `; ${lies.join('; ')}` : ''}.`]
  })
  return sentences.join(' ') || null
}

/** Every garment a person has worn up to a row (their wears and everything put on since), in order. */
function everWorn(script: Pick<ScratchScript, 'cast' | 'rows'>, id: string, upTo: number): string[] {
  const own = script.cast.find((voice) => voice.id === id)?.wears ?? []
  const added = script.rows.slice(0, upTo + 1).flatMap((row) => (row.wardrobe ?? []).filter((change) => castIdOf(script.cast, change.who) === id).flatMap((change) => change.on))
  return [...new Set([...own, ...added].map((item) => item.trim()).filter(Boolean))]
}

/** What everyone wears as a row opens, in words: "June wears a white blouse and black jeans (off: green apron)"; null when nobody's clothes are on record. */
export function wornWords(script: Pick<ScratchScript, 'cast' | 'rows'>, index: number, rows: readonly RowWardrobe[] = wardrobeRows(script)): string | null {
  const here = rows[index]
  if (!here) return null
  const parts = script.cast.flatMap((voice) => {
    const list = here.opening.get(voice.id)
    if (!list) return []
    const off = everWorn(script, voice.id, index - 1).filter((item) => !list.includes(item))
    return [`${nameOf(script.cast, voice.id)} wears ${list.length ? listWords(list) : 'nothing'}${off.length ? ` (off: ${off.join(', ')})` : ''}`]
  })
  return parts.join('; ') || null
}

// ---- the checks -------------------------------------------------------------------------------------------------------------

/** Garments the shared place words leave as "other" that do cover. */
const MORE_PLACES: readonly (readonly [GarmentPlace, RegExp])[] = [
  ['under-both', /\b(bikini|swimsuit|swimwear|bathing suit|leotard|bodysuit|teddy|corset|basque|one-piece)\b/i],
  ['both', /\b(wetsuit|catsuit|coveralls?|romper|kaftan|poncho|habit|cassock)\b/i],
]
const placeOf = (name: string): GarmentPlace => {
  const place = garmentPlace(name)
  return place !== 'other' ? place : MORE_PLACES.find(([, words]) => words.test(name))?.[0] ?? 'other'
}
const CHEST = new Set<GarmentPlace>(['top', 'both', 'under-top', 'under-both'])
const HIPS = new Set<GarmentPlace>(['lower', 'both', 'under-bottom', 'under-both'])

/** What a person's garments leave bare: the chest, the hips, both, or nothing. */
export function uncovered(list: readonly string[]): ('chest' | 'hips')[] {
  const places = list.map(placeOf)
  return [...places.some((place) => CHEST.has(place)) ? [] : ['chest' as const], ...places.some((place) => HIPS.has(place)) ? [] : ['hips' as const]]
}

/** Words that say someone is naked, nude, topless, undressed or bare. */
const NAKED = /\b(naked|nude|topless|undressed|unclothed|bare[- ]chested|bare[- ]breasted|nothing on|(?:stands?|standing|sits?|sitting|lies|lying|kneels?|kneeling|is|are|now|left|stays?) bare)\b/i
const TOPLESS = /\b(topless|bare[- ]chested|bare[- ]breasted)\b/i
/** Words that show a garment worn. */
const WEARING = /\b(wears?|wearing|wore|dressed in|still in|clad in|in (?:her|his|their) )/i

/** What a check needs besides the script: whether the workspace allows adult content, and the longest a row runs. */
export type WardrobeChecks = { adult: boolean; longest: number; garmentSeconds: number; quiet: number }

/** The words every adult-rule problem carries. */
const ADULT_RULE = 'that is allowed only when the cast states they are 18 or over and the workspace allows adult content'
/** The words of the problem for someone the words show bare without a name: nobody whose age cannot be read is shown bare. */
const UNNAMED_BARE = 'without naming who'
/**
 * Whether a problem is the adult rule's. These are never kept with a script, never laid out and never written into a row,
 * however many times they are sent: the other problems are the writer's to fix or leave, this one is not.
 */
export const isAdultRuleProblem = (problem: string) => problem.includes(ADULT_RULE) || problem.includes(UNNAMED_BARE)

/** Clothes that cover the chest or the hips, as words a row may use (not "top", which is mostly not a garment). */
const COVER = 'dress|gown|bra|bralette|panty|panties|knickers|thong|lingerie|underwear|underpants|briefs|boxers|shirt|t-shirt|tee|blouse|(?:crop|tank|halter|bikini|pyjama|pajama) top|sweater|jumper|hoodie|pants|trousers|jeans|shorts|skirt|leggings|swimsuit|bikini|robe|nightgown|nightdress|pyjamas|pajamas|bodysuit|leotard|uniform|clothes|clothing|outfit'
/** Words that take off what covers the chest or the hips. */
const STRIPS = new RegExp([
  `\\b(?:takes?|taking|pulls?|pulling|slips?|slipping|slides?|sliding|peels?|peeling|shrugs?|shrugging|tugs?|tugging|lifts?|lifting|drops?|dropping|lets?|kicks?)\\b[^.;!?]{0,50}?\\b(?:${COVER})\\b[^.;!?]{0,30}?\\b(?:off|away|down|open|fall|drop|slide)\\b`,
  `\\b(?:takes?|taking|pulls?|pulling|slips?|slipping|peels?|peeling|shrugs?|kicks?|steps?|stepping)\\s+(?:off|out of)\\b[^.;!?]{0,50}?\\b(?:${COVER})\\b`,
  `\\b(?:removes?|removing|unbuttons?|unbuttoning|unzips?|unzipping|undoes|undoing|unclasps?|unhooks?|unties|sheds?)\\b[^.;!?]{0,40}?\\b(?:${COVER})\\b`,
  `\\b(?:${COVER})\\b[^.;!?]{0,30}?\\b(?:comes?|slides?|slips?|falls?|drops?)\\s+(?:off|away|open|to the (?:floor|ground))\\b`,
  '\\bundress(?:es|ing|ed)?\\b', '\\bstrips?\\s+(?:naked|bare|down|off)\\b',
].join('|'), 'i')

/**
 * Why words Bit writes into a row himself, outside the script, may not go in; null when they may. Words that say someone is
 * bare, or that take off what covers the chest or the hips, need the script's record: a cast that names the person with an age
 * of 18 or over, in a workspace that allows adult content. Without a script they go through the script writer, where the adult
 * rule is checked on every row.
 */
export function bareWordsProblem(texts: readonly string[], cast: readonly ScriptCast[] | null, adult: boolean): string | null {
  for (const text of texts) {
    for (const sentence of sentencesOf(text)) {
      if (!NAKED.test(sentence) && !STRIPS.test(sentence)) continue
      const quoted = `"${clip(sentence)}"`
      if (!cast) return `These words leave someone bare or take off what covers them (${quoted}), and nobody's age is on record: cast the person first with the age the user or the story states (set_speaker(name="…", voice="…", age=…)), or hand the request to the script writer. Never state an age the user or the story does not give.`
      const whom = cast.filter((voice) => namesPerson(sentence, voice))
      if (!whom.length) return `These words leave someone bare or take off what covers them (${quoted}) ${UNNAMED_BARE}: name them as the script's cast does.`
      for (const voice of whom) {
        const age = typeof voice.age === 'number' && Number.isFinite(voice.age) ? voice.age : null
        const missing = [
          age === null ? `the cast states no age for ${nameOf(cast, voice.id)}` : age < 18 ? `the cast says ${nameOf(cast, voice.id)} is ${age}` : '',
          adult ? '' : 'this workspace does not allow adult content',
        ].filter(Boolean)
        if (missing.length) return `These words leave ${nameOf(cast, voice.id)} bare or take off what covers them (${quoted}): ${ADULT_RULE}, and ${missing.join(' and ')}. Keep ${nameOf(cast, voice.id)} covered.`
      }
    }
  }
  return null
}

/**
 * The cast the adult rule reads for words Bit writes himself: the script's cast, with each person's age from the string's voices
 * (`session.cast`, set_speaker's `age`) where the script states none, and the string's voices the script does not have; null
 * when neither has anyone.
 */
export function adultRuleCast(script: readonly ScriptCast[] | null, voices: readonly H3Speaker[]): ScriptCast[] | null {
  const ageOf = (speaker: H3Speaker | undefined) => typeof speaker?.age === 'number' && Number.isFinite(speaker.age) ? speaker.age : null
  const sameName = (a: string, b: string | undefined) => Boolean(b) && norm(a) === norm(b!)
  const merged: ScriptCast[] = (script ?? []).map((person) => {
    if (typeof person.age === 'number') return person
    const age = ageOf(voices.find((speaker) => speaker.id === person.id || sameName(person.name, speaker.name)))
    return age === null ? person : { ...person, age }
  })
  for (const speaker of voices) {
    if (!speaker.name?.trim() || merged.some((person) => person.id === speaker.id || sameName(person.name, speaker.name))) continue
    merged.push({ id: speaker.id, name: speaker.name.trim(), look: '', voice: speaker.voice, age: ageOf(speaker) })
  }
  return merged.length ? merged : null
}

/** Every adult-rule problem of a script's written rows, as it stands with this cast and this workspace. */
export function adultRuleProblems(script: Pick<ScratchScript, 'cast' | 'rows'>, adult: boolean): string[] {
  const rows = wardrobeRows(script)
  return script.rows.flatMap((row, index) => row.keep || !row.written ? []
    : wardrobeProblems(script, index, rows, { adult, longest: Number.MAX_SAFE_INTEGER, garmentSeconds: 0, quiet: 0 }).filter(isAdultRuleProblem))
}

/**
 * What is wrong with one written row's clothes, one sentence each with its row and its fix: a change of someone not in the cast or
 * whose clothes are not on record; a change that takes off what the person does not wear or puts on what they wear; a change no
 * action of the row tells (allowed only between scenes, on a row that opens one); words that take a garment off or put one on with
 * no change recorded, that say someone is bare while the record dresses them, or that show a garment worn that is off; more
 * changes than a row holds; and the adult rule.
 */
export function wardrobeProblems(script: Pick<ScratchScript, 'cast' | 'rows'>, index: number, rows: readonly RowWardrobe[], checks: WardrobeChecks): string[] {
  const row = script.rows[index]!
  const here = rows[index]!
  const at = `Row ${index + 1}`
  const problems: string[] = []
  const { cast } = script
  const changes = row.wardrobe ?? []
  const people = inFrame(row, cast)

  // the changes, each against what the person wears at that moment
  let state = new Map(index > 0 ? rows[index - 1]!.end : startWorn(cast))
  for (const change of [...here.before, ...here.during]) {
    const id = castIdOf(cast, change.who)
    if (!id) { problems.push(`${at}'s wardrobe names "${change.who}", who is not in the cast: name someone of the cast, or add them to the cast with what they wear.`); continue }
    const name = nameOf(cast, id)
    const list = state.get(id)
    if (!list) { problems.push(`${at} changes ${name}'s clothes, but the cast has no wears for ${name}: give them wears, what they wear when the story starts.`); continue }
    for (const item of change.off) {
      if (!garmentOf(item, list)) problems.push(`${at} takes "${item}" off ${name}, who does not wear it then (${name} wears ${list.length ? list.join(', ') : 'nothing'}): take off only what the record has on them.`)
    }
    for (const item of change.on) {
      if (garmentOf(item, list)) problems.push(`${at} puts "${item}" on ${name}, who wears it already: put on only what is off.`)
    }
    state = new Map(applied(state, [change], cast))
  }

  // every change is shown by an action of the row, unless it happened between scenes
  for (const change of here.during) {
    const id = castIdOf(cast, change.who)
    if (!id) continue
    const name = nameOf(cast, id)
    for (const item of untold(row, cast, change)) {
      const off = change.off.includes(item)
      problems.push(`${at} records ${name} ${off ? 'taking off' : 'putting on'} the ${item}, but no action of the row shows it: add an action of its own that names ${name} and the ${item} (which hand does what, how it moves, where it ends up: "${name} ${off ? `unbuttons the ${item} and lets it slide off onto the chair` : `pulls the ${item} on and smooths it down`}"), or take it out of the wardrobe.`)
    }
  }

  // the words against the record
  const known = [...new Set([...cast.flatMap((voice) => voice.wears ?? []), ...script.rows.flatMap((one) => (one.wardrobe ?? []).flatMap((change) => change.on))].map((item) => item.trim()).filter(Boolean))]
  const recorded = (way: 'off' | 'on', garment: string) => changes.some((change) => change[way].some((item) => namesGarment(item, garment) || namesGarment(garment, item)))
  const texts: { text: string; opening: boolean }[] = [
    { text: row.opens, opening: true },
    ...row.events.flatMap((event) => event.kind === 'action' ? [{ text: event.text, opening: false }] : event.kind === 'line' ? [{ text: event.action, opening: false }] : [{ text: event.text, opening: false }]),
    { text: row.ends, opening: false },
  ].filter((item) => item.text.trim())
  const told = new Set<string>()
  for (const { text } of texts) {
    for (const way of ['off', 'on'] as const) {
      for (const garment of garmentsChanging(text, named(known), way)) {
        if (recorded(way, garment.name) || told.has(`${way}:${garment.name}`)) continue
        told.add(`${way}:${garment.name}`)
        const wearer = cast.find((voice) => (voice.wears ?? []).includes(garment.name))?.name.trim() || 'who'
        problems.push(`${at}'s words ${way === 'off' ? 'take' : 'put'} the ${garment.name} ${way} ("${clip(text)}") but its wardrobe records no such change: add {"who": "${wearer}", "${way}": ["${garment.name}"]} to the row's wardrobe, or take the words out.`)
      }
    }
    if (!changes.some((change) => change.on.length) && !told.has('on:*')) {
      const sentence = sentencesOf(text).find((one) => ON_WORDS.test(one) && CLOTHES.test(one) && !garmentsChanging(one, named(known), 'on').length)
      if (sentence) { told.add('on:*'); problems.push(`${at}'s words put clothes on ("${clip(sentence)}") but its wardrobe records nothing going on: add the change ({"who": "...", "on": ["..."]}), or take the words out.`) }
    }
  }

  // who the words say is bare, and what they show worn
  const bare = new Map<string, string>()
  for (const { text, opening } of texts) {
    for (const sentence of sentencesOf(text)) {
      const naked = NAKED.exec(sentence)?.[0]
      const wearing = WEARING.test(sentence)
      if (!naked && !wearing) continue
      const whom = cast.filter((voice) => namesPerson(sentence, voice)).map((voice) => voice.id)
      const subjects = whom.length ? whom : people.length === 1 ? people : []
      if (naked && !subjects.length) {
        problems.push(`${at}'s words say someone is bare ("${clip(sentence)}") ${UNNAMED_BARE}: name them, as the cast does.`)
        continue
      }
      for (const id of subjects) {
        const list = (opening ? here.opening : here.end).get(id)
        const name = nameOf(cast, id)
        if (naked) {
          bare.set(id, sentence)
          const still = list ? (TOPLESS.test(naked) ? list.filter((item) => CHEST.has(placeOf(item))) : list.filter((item) => CHEST.has(placeOf(item)) || HIPS.has(placeOf(item)))) : []
          if (still.length) problems.push(`${at}'s words say ${name} is ${naked.toLowerCase()} ("${clip(sentence)}") but the record has ${name} in ${still.join(', ')} then: nobody is suddenly undressed. Take each garment off in an action of its own (and the wardrobe), or change the words.`)
        }
        if (wearing && list) {
          const off = everWorn(script, id, index).filter((item) => !list.includes(item))
          for (const garment of garmentsNamed(sentence, named(off))) {
            problems.push(`${at}'s words show ${name} in the ${garment.name} ("${clip(sentence)}"), which is off by then: say what ${name} wears now (${list.length ? list.join(', ') : 'nothing'}), or put it back on in an action and the wardrobe.`)
          }
        }
      }
    }
  }

  // time: each garment is an action of its own with real seconds
  const garments = here.during.reduce((sum, change) => sum + itemsOf(change).length, 0)
  if (garments && garments * checks.garmentSeconds + checks.quiet > checks.longest) {
    problems.push(`${at} changes ${garments} garments: each takes about ${checks.garmentSeconds} s, more than the longest row holds (${checks.longest} s). Split it: one garment or two a row.`)
  }

  // the adult rule: nothing covering the chest or the hips only for a stated adult, while the workspace allows adult content
  const changed = new Set([...here.before, ...here.during].map((change) => castIdOf(cast, change.who)).filter((id): id is string => id !== null))
  const shown = new Set([...people, ...changed, ...bare.keys()])
  for (const id of shown) {
    const voice = cast.find((item) => item.id === id)
    if (!voice) continue
    const ends = here.end.get(id)
    const opens = here.opening.get(id)
    const parts = new Set<'chest' | 'hips'>()
    if (ends && (changed.has(id) || here.scene)) for (const part of uncovered(ends)) parts.add(part)
    if (opens && here.scene) for (const part of uncovered(opens)) parts.add(part)
    const said = bare.get(id)
    if (said) for (const part of TOPLESS.test(said) ? ['chest' as const] : ['chest' as const, 'hips' as const]) parts.add(part)
    if (!parts.size) continue
    const age = typeof voice.age === 'number' && Number.isFinite(voice.age) ? voice.age : null
    const missing = [
      age === null ? `the cast states no age for ${nameOf(cast, id)}` : age < 18 ? `the cast says ${nameOf(cast, id)} is ${age}` : '',
      checks.adult ? '' : 'this workspace does not allow adult content',
    ].filter(Boolean)
    if (!missing.length) continue
    problems.push(`${at} leaves ${nameOf(cast, id)} with nothing covering the ${[...parts].join(' or the ')}: ${ADULT_RULE}, and ${missing.join(' and ')}. Keep ${nameOf(cast, id)} covered: leave a garment on, or list what they wear underneath in their wears.`)
  }
  return problems
}

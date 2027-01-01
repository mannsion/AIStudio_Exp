import type { PromptStyle } from '~/lib/engines'
import { editStyleOf, pictureName } from '~/lib/image-inference/edit-style'

/**
 * The words the design is drawn from: the character's whole body standing in a T pose, front view, long lens, plain background,
 * always an adult, bare where the workspace allows adult content and in plain underwear otherwise. Fitted to the engine's prompt
 * style (prose sentences, comma-joined phrases or tags). An engine that takes no negative prompt gets only positive words (a "no
 * shoes" there draws shoes); one that takes a negative prompt gets the things to leave out there. Pure.
 *
 * The recipe is the People flow's body picture (backup/people-pipeline-2026-11-11, server/turnaround-words.ts `bodyPrompt`): the
 * adult clause and guard are kept exactly, the pose and face sentences word for word, the rest said positively.
 *
 * The brief's own body is said twice: in its words first, then again last ("The body, exactly as described: …"), as the default
 * build is, since the fixed sentences in between drown a goblin's long arms, big hands and pot belly said only once. A build is
 * asked for only by the words about the whole figure (before "with") and the body's parts, never by "a big nose" or "large eyes".
 *
 * Hair: none, on any character. The body picture is the mold the sculpt, the skeleton and the skin are grown from, and hair drawn
 * on it is sculpted onto the head as a lump the skin must then guess a skull under; hair is a wearable of its own, made by the hair
 * model. So the body picture and the portrait are always drawn bald (the scalp, the hairline's skin and both ears bare; the eyebrows
 * and the eyelashes stay: they are the face's), every hair word of the brief is left out of their words, and only the hair picture
 * (`portraitWords` with `frame` 'hair'), which the hair model alone reads, draws the hair as the brief describes it (`hairOf`).
 */

export type Body = 'bare' | 'underwear'

/** How the character's body picture is dressed: bare where the workspace allows adult content, else plain underwear. */
export const bodyOf = (adultContent: boolean): Body => adultContent ? 'bare' : 'underwear'

/** Whose body the words describe, by their pronouns and nouns: 'woman', 'man', or 'either' when they say both or neither. */
export function bodySex(description: string): 'woman' | 'man' | 'either' {
  const text = description.toLowerCase()
  const woman = /\b(woman|women|female|girl|lady|she|her|hers)\b/.test(text)
  const man = /\b(man|men|male|boy|guy|gentleman|he|his)\b/.test(text)
  return woman && !man ? 'woman' : man && !woman ? 'man' : 'either'
}

/** A description that asks for no hair: the head is drawn bald. */
/**
 * The build the brief's own words state for the character, for the grow's skeleton stage (`grow_skeleton` `sexHint`): 'female' or
 * 'male' when the description says one and not the other, else null (the build is then read from the sculpt alone). A lanky
 * goblin man's narrow trunk fits a woman's body as well as a man's; his description says which head he has.
 */
export function sexHint(description: string): 'female' | 'male' | null {
  const sex = bodySex(description)
  return sex === 'woman' ? 'female' : sex === 'man' ? 'male' : null
}

export const hairless = (description: string) => /\b(bald|shaved head|shaven head|no hair|hairless)\b/i.test(description)

const MUSCULAR = /\b(muscul\w*|athletic|toned|ripped|shredded|abs|six-pack|bodybuilder|brawny|burly|wiry|sinewy)\b/i
// the words that ask for a build of their own: without one the standing default for the sex is said
const BUILD_WORDS = /\b(slim|slender|slight|skinny|thin|petite|small|tiny|flat|lean|athletic|muscul\w*|buff|ripped|toned|stocky|heavy|heavyset|fat|plus[- ]size|chubby|curvy|voluptuous|stout|burly|plump|bulky|short|tall|broad|big|huge|large|giant|thick|chibi|massive|enormous|gaunt|bony|frail|pear-shaped|apple-shaped|wiry|sinewy|lanky|gangly|gangling|scrawny|lithe|svelte|willowy|hulking|portly|pudgy|potbellied|pot-bellied|brawny)\b/gi
// the body's parts: a stretch of the description that names one says how the body is built
const BODY_PARTS = /\b(arms?|hands?|fingers?|legs?|feet|foot|toes?|thighs?|calf|calves|knees?|belly|pot-?belly|stomach|gut|paunch|waist|hips?|torso|trunk|chest|breasts?|bust|shoulders?|neck|buttocks|bottom|limbs?|build|frame|figure|physique|body)\b/i
// the words that name the hair and its style
const HAIR_WORDS = /\b(hair|hairstyle|haircut|bob|bun|buns|ponytail|pigtails?|braids?|plaits?|locks|curls|ringlets|afro|dreadlocks|dreads|mohawk|fringe|bangs|mane|updo|topknot|cornrows|buzz\w*|crew[- ]?cut|pixie|undercut|flat[- ]?top)\b/i
// a cut already close to the head, kept as described
const CLOSE_CUT = /\b(buzz(?:ed|[- ]?cut)?|crew[- ]?cut|pixie|close[- ]cropped|cropped|crop|shaved|shaven|undercut|flat[- ]?top|high and tight)\b/i
const HAIR_COLOURS = /^(?:auburn|red|ginger|copper|strawberry|blonde?|platinum|golden|honey|sandy|ash|brown|chestnut|brunette|dark|black|jet|raven|grey|gray|silver|white|pink|blue|green|purple|violet|lilac|teal|turquoise|orange|lavender|mint|light|pale|bright|deep|dirty|salt|pepper)(?:-(?:auburn|red|ginger|copper|blonde?|brown|black|grey|gray|silver|white|pink|blue|green|purple|gold|golden))?$/i

/** The People flow's default builds (the user's words: "healthy, properly proportioned, busty"), said positively. */
export const DEFAULT_BUILDS = {
  woman: 'A beautiful hourglass figure on a slender frame, like a swimsuit model: large, full, heavy, round breasts, a narrow waist, a flat smooth stomach, gently curved hips, long slim straight legs with slender thighs and slim calves, slender arms. Tall and long-legged: her legs are half of her height. Soft smooth healthy skin.',
  man: 'A healthy, well-proportioned, lightly athletic man: broad shoulders, a solid chest, a lean waist, a flat smooth stomach, long straight legs with slim strong thighs and calves, strong arms. Tall and long-legged: his legs are half of his height. Smooth healthy skin.',
  either: 'A healthy, well-proportioned adult figure on a slender frame: a narrow waist, gently curved hips, long slim straight legs with slender thighs and slim calves, slender arms. Tall and long-legged: the legs are half of the height. Smooth healthy skin.',
} as const

// the People flow's words, with the hands' direction said outright: "palms facing the viewer" alone drew raised stop-hands on a heavy
// figure (wrists level, fingers pointing up), which no sculpt can be measured from
const T_POSE = 'Standing in a T-pose, arms stretched straight out to the sides at shoulder height with straight wrists. Each hand continues the straight line of its arm, its fingertips pointing horizontally outward toward the left and right edges of the picture, level with the shoulders. Both hands are open and flat with the palms facing the viewer: the thumb and all four fingers of each hand fully extended, straight and spread apart with a clear gap between each finger, natural hand anatomy, empty hands. Standing upright and symmetric, both legs straight, the feet shoulder-width apart and flat on the ground with the whole sole down, toes pointing straight forward, open space between the legs all the way from the thighs down to the ankles, the two feet well clear of each other.'
const FACE = 'Relaxed neutral expression, smooth brow, mouth closed, eyes open looking straight ahead.'
// the body picture is bald whatever the brief says of the hair (the hair model makes it, from the hair picture): the skull's whole
// shape, the hairline's skin, the ears and the neck read, and nothing is fused onto them. Said in positive words only: an engine
// with no negative prompt draws what a "no" names
const BALD = 'Completely bald for this picture: a smooth clean bare scalp from the forehead over the top of the head to the nape, the whole shape of the skull visible, both ears, the neck, the shoulders and the back bare. Only the eyebrows and the eyelashes are kept.'
// the arms' length said outright: drawn to fit a frame, a T pose's arms came out a fifth short
const ARMS = 'Full-length adult arms: the span from fingertip to fingertip is at least as wide as the figure is tall.'
const FRAME = 'Full body from head to toe and from fingertip to fingertip, the whole figure inside the frame with clear space above the head, below the feet and beyond both hands, front view, eye-level, shot from far away with a long telephoto lens so the figure looks nearly orthographic, centered, the figure fills about 85% of the frame.'
const LIGHT = 'Soft, even studio lighting with soft gentle shadows.'
const RENDER = 'Rendered as a 3D model: a solid sculpted figure with soft gradual shading and real volume, smooth clean skin.'
const SOFT = 'A soft smooth body with smooth even skin.'
const BACKGROUND = 'Plain white background, a clean empty studio.'
const TOP = 'a smooth seamless sports-bra top with wide flat straps that follows the shape of the bust closely'

const sentence = (text: string) => {
  const clean = text.trim()
  return clean ? (/[.!?]$/.test(clean) ? clean : `${clean}.`) : ''
}
const strip = (text: string) => text.trim().replace(/[.\s]+$/, '')
const upFirst = (text: string) => text ? text[0]!.toUpperCase() + text.slice(1) : text

function bodyWords(body: Body, sex: 'woman' | 'man' | 'either'): string {
  if (body === 'bare') return 'Completely naked, the whole bare body visible from head to toe, barefoot.'
  const wear = sex === 'woman' ? `${TOP}, and briefs` : sex === 'man' ? 'trunks' : `for a woman ${TOP} and briefs, for a man trunks`
  return `Wearing only plain fitted dark grey underwear: ${wear}. Barefoot, bare hands.`
}

// what a body picture never shows: things worn or held (clothes are made later, by their own engine; so is nakedness, which the workspace's
// adult setting decides), where the picture is and how it is lit, and how the figure stands or seems (the pose is fixed and the face neutral)

/**
 * The labels a list or a form puts before its items ("Body: …", "Hair, …"). A label is never a trait. One that is a part of the head or
 * body (`NOUN_LABELS`) names the part for items that only say how it looks ("Skin, smooth, clear" is "smooth, clear skin"); one that
 * stands for something the pictures leave out (`OUT_LABELS`) takes its items with it.
 */
const PLAIN_LABELS = new Set(['body', 'build', 'figure', 'physique', 'proportions', 'frame', 'age', 'height', 'gender', 'sex', 'species', 'race', 'appearance', 'look', 'looks', 'features', 'description', 'overview', 'summary', 'character', 'details', 'traits', 'general', 'overall', 'anatomy', 'head', 'face shape'])
const NOUN_LABELS: Record<string, string> = {
  face: 'face', skin: 'skin', complexion: 'skin', hair: 'hair', hairstyle: 'hair', eyes: 'eyes', eye: 'eyes', nose: 'nose', lips: 'lips', mouth: 'mouth', ears: 'ears', eyebrows: 'eyebrows', brows: 'eyebrows',
  legs: 'legs', arms: 'arms', hands: 'hands', feet: 'feet', waist: 'waist', hips: 'hips', bust: 'bust', chest: 'chest', breasts: 'breasts', shoulders: 'shoulders', neck: 'neck', torso: 'torso',
}
const OUT_LABELS: Record<string, 'worn' | 'setting' | 'pose' | 'note'> = {
  clothing: 'worn', clothes: 'worn', outfit: 'worn', attire: 'worn', accessories: 'worn', jewellery: 'worn', jewelry: 'worn', footwear: 'worn', props: 'worn',
  background: 'setting', setting: 'setting', lighting: 'setting', environment: 'setting', scene: 'setting',
  pose: 'pose', posture: 'pose', expression: 'pose', personality: 'pose', demeanour: 'pose', demeanor: 'pose', manner: 'pose', vibe: 'pose', mood: 'pose', presence: 'pose',
  notes: 'note', note: 'note', name: 'note', style: 'note', 'added': 'note',
}
// whom the words are about: a lead made of adjectives alone ("A tall", "slender woman with…") runs on to the first of these
const PERSON = /\b(woman|women|man|men|girl|boy|lady|guy|gentleman|female|male|person|human|humanoid|elf|elves|dwarf|orc|goblin|ogre|troll|giant|alien|android|robot|cyborg|vampire|demon|angel|fairy|mermaid|centaur|creature|being|character|knight|warrior|mage|wizard|witch|queen|king|princess|prince|monster|beast|adult|dragonborn|tiefling|catgirl|foxgirl|kitsune|succubus|golem)\b/i
// age words belong to the lead (a stretch of them after it): "about 20 years old", "early twenties", "in her thirties"
const AGE_WORDS = /\b(\d{1,3}\s*-?\s*(?:years?|yrs?)(?:\s*-?\s*old)?|y\/o|(?:early|mid|late)[- ]?(?:teens|twenties|thirties|forties|fifties|sixties|seventies)|twenties|thirties|forties|fifties|sixties|seventies|aged?\s+\d+|middle[- ]aged|elderly|young adult|in (?:his|her|their) \w+)\b/i

/** Why a stretch of a description is left out of the pictures. */
export type LeftOut = { words: string; why: 'worn' | 'setting' | 'pose' | 'note' | 'technique' }

/** A stretch of a description with the label it stood under: `noun` names the part the label is (items that only say how it looks join it), `out` says the label's items are left out. */
interface Stretch { text: string; noun: string | null; out: LeftOut['why'] | null }

/** The label a stretch is, or null: "Body", "**Hair:**", "- Skin", "Hair and eyes". */
function labelOf(stretch: string): Omit<Stretch, 'text'> | null {
  const words = stretch.toLowerCase().replace(/[*_#>]+/g, '').replace(/^[\s\-–—•\d.)]+/, '').replace(/[\s:\-–—]+$/, '').split(/\s*(?:,|&|\/|\band\b)\s*/).filter(Boolean)
  if (!words.length || words.length > 3) return null
  const known = (word: string) => PLAIN_LABELS.has(word) || Object.hasOwn(NOUN_LABELS, word) || Object.hasOwn(OUT_LABELS, word)
  if (!words.every(known)) return null
  const out = words.map((word) => OUT_LABELS[word]).find(Boolean) ?? null
  const nouns = new Set(words.map((word) => NOUN_LABELS[word] ?? null))
  return { noun: nouns.size === 1 ? [...nouns][0] ?? null : null, out }
}

/**
 * A description in its stretches, in order: split at sentence ends, line ends, colons, semicolons and commas; list marks, bold marks and
 * a third-person lead ("She has", "He is") taken off; the labels taken out and remembered for the items after them. A label holds
 * until the sentence or line ends. Notes in brackets are collected in `notes`.
 */
function stretchesOf(description: string, notes?: LeftOut[]): Stretch[] {
  const text = description.replace(/\(([^()]*)\)/g, (_all, note: string) => { if (note.trim() && notes) notes.push({ words: note.trim(), why: 'note' }); return ' ' })
  const found: Stretch[] = []
  for (const sentence of text.split(/(?<=[.!?])\s+|\n+/)) {
    let label: Omit<Stretch, 'text'> = { noun: null, out: null }
    for (const part of sentence.split(/:\s+|:$|\s*[,;]\s*/)) {
      const clean = part.replace(/[*_]+/g, '').replace(/^[\s\-–—•>#]+/, '').replace(/^(?:(?:she|he|they|it)\s+(?:has|have|is|are)|has|have|having|featuring|features)\s+/i, '').trim().replace(/[.!?\s]+$/, '')
      if (!clean) continue
      const named = labelOf(clean)
      if (named) { label = named; continue }
      found.push({ text: clean, ...label })
    }
  }
  return found
}

/** Whether a stretch names a part of the head or the body or the hair. */
const namesPart = (text: string) => HEAD_PARTS.test(text) || BODY_PARTS.test(text) || HAIR_WORDS.test(text)

/**
 * The stretches as a comma list of traits: the items under a part's label that only say how it looks join the part ("Skin, smooth,
 * clear, healthy glow" is "smooth clear skin with healthy glow"; "Hair, long, black" is "long black hair").
 */
function listOf(stretches: readonly Stretch[]): string[] {
  const pieces: string[] = []
  let run: { noun: string; singles: string[]; phrases: string[] } | null = null
  const flush = () => {
    if (run) pieces.push(`${run.singles.length ? `${run.singles.join(' ')} ` : ''}${run.noun}${run.phrases.length ? ` with ${run.phrases.join(' and ')}` : ''}`)
    run = null
  }
  for (const stretch of stretches) {
    if (!stretch.noun || namesPart(stretch.text)) { flush(); pieces.push(stretch.text); continue }
    if (run && run.noun !== stretch.noun) flush()
    run ??= { noun: stretch.noun, singles: [], phrases: [] }
    ;(/\s/.test(stretch.text) ? run.phrases : run.singles).push(stretch.text)
  }
  flush()
  return pieces
}

/**
 * The description in its stretches: `lead`, the words about the whole figure (up to its first "with", with the stretches that only say
 * the age after it, and a lead of adjectives alone run on to the noun: "A tall, slender woman"), and the stretches after it, each
 * without its "with" or "and"; `joined` says whether the description joined them to the lead with "with" (else with a comma). Reads
 * sentences, comma lists and labelled sections alike (`stretchesOf`). Pure.
 */
export function descriptionParts(description: string): { lead: string; rest: string[]; joined: 'with' | ',' } {
  const pieces = listOf(stretchesOf(description))
  let first = pieces.shift() ?? ''
  // a lead without anyone in it takes the short stretches before the first that names whom the words are about
  if (first && !PERSON.test(first)) {
    for (let at = 0; at < Math.min(3, pieces.length); at++) {
      const head = pieces[at]!.split(/\s+with\s+/i)[0]!
      if (namesPart(head) || head.split(/\s+/).length > 4) break
      if (PERSON.test(head)) {
        const merged = pieces.splice(0, at + 1)
        const [last, ...more] = merged.pop()!.split(/\s+(?=with\s)/i)
        first = [first, ...merged, last].join(', ')
        if (more.length) pieces.unshift(more.join(' '))
        break
      }
    }
  }
  const at = first.search(/\swith\s/i)
  let lead = at < 0 ? first.trim() : first.slice(0, at).trim()
  const rest = [...at < 0 ? [] : [first.slice(at).trim()], ...pieces].map((part) => part.replace(/^(?:and|with)\s+/i, '').trim()).filter(Boolean)
  // the age after the lead is part of it
  while (rest.length && AGE_WORDS.test(rest[0]!) && !namesPart(rest[0]!)) lead = `${lead}, ${rest.shift()}`
  return { lead, rest, joined: at < 0 ? ',' : 'with' }
}

/**
 * How the brief's words build the body: the build words said of the whole figure (`builds`: "wiry", "tall", "slender") and the
 * stretches that name a part of the body (`parts`: "a small pot belly", "long arms and big hands and feet"). Pure.
 */
export function bodyTraits(description: string): { builds: string[]; parts: string[] } {
  const { lead, rest } = descriptionParts(description)
  const builds = [...new Set([...lead.matchAll(BUILD_WORDS)].map((match) => match[0].toLowerCase()))]
  const parts = rest.filter((part) => BODY_PARTS.test(part) && !HAIR_WORDS.test(part))
  return { builds, parts }
}

/** The brief's body as one list of items: its builds joined ("tall and slender"), then its parts; empty when it states none. */
function traitItems(description: string): string[] {
  const { builds, parts } = bodyTraits(description)
  return [...builds.length ? [builds.join(' and ')] : [], ...parts]
}

/**
 * The hair the brief describes: `bald`, else the stretch that names it (`words`: "shoulder-length wavy auburn hair", "a short dark
 * bob"), its colour words (`colour`: "auburn", "dark") and whether it is a cut already close to the head (`close`). Pure.
 */
export interface Hair { bald: boolean; words: string | null; colour: string | null; close: boolean }
export function hairOf(description: string): Hair {
  if (hairless(description)) return { bald: true, words: null, colour: null, close: false }
  const { rest } = descriptionParts(description)
  // the hair may share a stretch with other words: "long red hair and green eyes"; its pieces are said together: "red hair and bangs"
  const pieces = rest.flatMap((part) => part.split(/\s+and\s+/i)).filter((piece) => HAIR_WORDS.test(piece))
  if (!pieces.length) return { bald: false, words: null, colour: null, close: false }
  const words = pieces.join(' and ')
  const colour = words.split(/\s+/).map((word) => word.replace(/[^a-z-]/gi, '')).filter((word) => HAIR_COLOURS.test(word)).join(' ') || null
  return { bald: false, words, colour, close: CLOSE_CUT.test(words) }
}

/** The parts of the head and its skin a brief can name: what a close-up shows and the small face of a body picture loses. */
const HEAD_PARTS = /\b(face|eyes?|eyebrows?|brows?|eyelids?|lids|lashes|nose|nostrils?|mouth|lips?|teeth|tooth|tusks?|fangs?|tongue|ears?|jaw|jawline|chin|cheeks?|cheekbones?|forehead|temples?|head|skull|horns?|antlers?|antennae?|beard|moustache|mustache|stubble|whiskers?|scars?|freckles?|freckled|moles?|wrinkles?|tattoos?|skin|complexion|snout|muzzle|beak|gills?|neck)\b/i

/**
 * What the brief says of the head: the pieces that name a part of the face, the head, its skin or the neck ("small deep-set
 * yellow eyes", "two short tusks rising from the lower jaw"), in the brief's order, without the hair (the portrait's hair has its
 * own sentence). The portrait says them again: the face of the body picture it is edited from is too small to read them from.
 * Pure.
 */
export function headTraits(description: string): string[] {
  const { rest } = descriptionParts(description)
  return rest.flatMap((part) => part.split(/\s+and\s+/i)).map((piece) => piece.trim()).filter((piece) => HEAD_PARTS.test(piece) && !HAIR_WORDS.test(piece))
}

/**
 * The description as the body picture says it: as written (as a plain list: labels taken out, a part's items joined to it), except that
 * the hairstyle is taken out of it: the body picture is bald, and a hair word left in it draws hair.
 */
export function bodyDescription(description: string): string {
  const hair = hairOf(description)
  if (!hair.words) return listOf(stretchesOf(description)).join(', ')
  const { lead, rest, joined } = descriptionParts(description)
  const kept = rest.map((part) => part.split(/\s+and\s+/i).filter((piece) => !HAIR_WORDS.test(piece)).join(' and ')).filter(Boolean)
  return kept.length ? `${lead}${joined === 'with' ? ' with ' : ', '}${kept.join(', ')}` : lead
}

/** The hair sentence of the body picture: bald, always. */
const hairSentence = (): string => BALD

/** The build said in the words: the description's own when it asks for one (of the whole figure or of its parts), else the default for the sex. */
function buildOf(description: string): { words: string; asked: boolean } {
  return traitItems(description).length ? { words: '', asked: true } : { words: DEFAULT_BUILDS[bodySex(description)], asked: false }
}

/** The brief's own body said again, last, so the fixed sentences do not drown it; empty when it states none. */
function exactBody(description: string): string {
  const items = traitItems(description)
  return items.length ? `The body, exactly as described: ${items.join(', ')}.` : ''
}

export interface DesignBrief {
  /** The user's words for the character. */
  description: string
  /** The look's style words (anime, realistic, clay…). */
  style: string
  body: Body
}

export interface EngineWords {
  style: PromptStyle
  /** Whether the engine's generation takes a negative prompt. */
  negative: boolean
}

export interface DesignWords {
  prompt: string
  /** What to leave out, for engines that take a negative prompt; null otherwise. */
  negative: string | null
}

/** What is left out of the picture, for engines with a negative prompt. */
function negativeWords(body: Body, style: PromptStyle, description: string): string {
  // short arms are left out unless the brief says how its arms are
  const armsSaid = bodyTraits(description).parts.some((part) => /\barms?\b/i.test(part))
  const items = [
    'child', 'teenager', 'childlike body', 'small stature',
    'cropped', 'cut off feet', 'cut off hands', 'close-up', ...armsSaid ? [] : ['short arms'],
    'shoes', 'socks', 'gloves', 'hat', 'glasses', 'jewellery', 'belt', 'props', 'weapon', 'held object',
    'hair', 'hair on the head', 'hairstyle', 'bangs', 'ponytail', 'braid', 'hair bun', 'wig', 'hat', 'headscarf', 'stubble on the scalp',
    'arms down', 'hands on hips', 'raised hands', 'bent wrists', 'fists', 'crossed legs', 'feet together',
    'outlines', 'line art', 'ink lines', 'cel shading', 'flat colour', 'hard shadows',
    'text', 'watermark', 'ground shadow', 'busy background',
    ...body === 'bare' ? ['clothes', 'underwear', 'swimsuit'] : ['nude', 'nipples', 'genitals', 'clothes over the underwear'],
  ]
  return style === 'prose' ? `${items.join(', ')}.` : items.join(', ')
}

/** Prose: one paragraph of sentences, the build said again last so the fixed sentences do not drown it. */
function proseWords(brief: DesignBrief): string {
  const sex = bodySex(brief.description)
  const build = buildOf(brief.description)
  const soft = MUSCULAR.test(brief.description) ? '' : SOFT
  return [
    sentence(upFirst(bodyDescription(brief.description))), hairSentence(), build.words, soft, bodyWords(brief.body, sex),
    T_POSE, ARMS, FACE, FRAME, LIGHT, sentence(brief.style), RENDER, BACKGROUND,
    build.asked ? exactBody(brief.description) : `The body, exactly: ${strip(build.words)}.`,
  ].filter(Boolean).join(' ')
}

/** Phrases: short concrete phrases, comma-joined. */
function phraseWords(brief: DesignBrief): string[] {
  const sex = bodySex(brief.description)
  const build = buildOf(brief.description)
  return [
    strip(bodyDescription(brief.description)),
    'completely bald, smooth bare scalp, the whole skull, both ears, the neck and the shoulders bare, eyebrows and eyelashes kept',
    ...build.asked ? [strip(exactBody(brief.description))] : [strip(build.words)],
    ...MUSCULAR.test(brief.description) ? [] : ['soft smooth body'],
    brief.body === 'bare' ? 'completely naked, whole bare body visible, barefoot' : `plain fitted dark grey underwear, ${sex === 'man' ? 'trunks' : sex === 'woman' ? 'sports-bra top and briefs' : 'sports-bra top and briefs or trunks'}, barefoot`,
    'standing in a T-pose', 'arms straight out to the sides at shoulder height', 'full-length arms, fingertip to fingertip at least as wide as the figure is tall', 'hands in line with the arms', 'fingertips pointing outward to the sides', 'open flat hands with palms facing the viewer', 'all fingers spread apart', 'empty hands',
    'legs straight', 'feet shoulder-width apart', 'feet flat on the ground', 'toes pointing forward',
    'relaxed neutral expression', 'mouth closed', 'eyes looking straight ahead',
    'full body from head to toe and from fingertip to fingertip', 'clear space around the whole figure', 'front view', 'eye-level', 'long telephoto lens', 'nearly orthographic', 'centered',
    'soft even studio lighting', ...brief.style.trim() ? [strip(brief.style)] : [], '3D model render with soft gradual shading', 'plain white background',
  ]
}

/** Tags: the tag lines' vocabulary, comma-joined; the adult clause stays whole as one item. */
function tagWords(brief: DesignBrief): string[] {
  const sex = bodySex(brief.description)
  return [
    strip(bodyDescription(brief.description)), 'adult', sex === 'woman' ? 'mature female' : sex === 'man' ? 'mature male' : 'adult',
    ...traitItems(brief.description),
    'solo', 'full body', 'standing', 't-pose', 'arms outstretched', 'spread arms', 'open hands', 'spread fingers', 'palms', 'legs apart', 'straight legs', 'barefoot',
    'expressionless', 'closed mouth', 'looking at viewer', 'front view', 'straight-on',
    'bald', 'bald head', 'bare scalp', 'forehead', 'ears', 'bare shoulders',
    ...brief.body === 'bare' ? ['completely nude', 'nude'] : ['underwear', 'grey underwear', sex === 'man' ? 'male underwear' : 'sports bra', ...sex === 'man' ? [] : ['panties']],
    ...brief.style.trim() ? [strip(brief.style)] : [], '3d', 'soft lighting', 'simple background', 'white background',
  ]
}

/** The design's prompt (and negative) for an engine of this prompt style. */
export function designWords(brief: DesignBrief, engine: EngineWords): DesignWords {
  const prompt = engine.style === 'prose' ? proseWords(brief)
    : [...new Set(engine.style === 'tags' ? tagWords(brief) : phraseWords(brief))].filter(Boolean).join(', ')
  return { prompt, negative: engine.negative ? negativeWords(brief.body, engine.style, brief.description) : null }
}

/** Words that say what not to draw: an engine without a negative prompt draws them. */
export const NEGATION = /\b(no|not|without|never|nothing|none|nor|neither|avoid)\b|n't\b/i

/** How an edit engine is written to: an instruction or a whole caption of the result, and the name its first picture goes by. */
export interface EditWords {
  form: 'instruction' | 'caption'
  /** The picture edited as the engine's words name it: `<Picture 1>` (MiniMax H3 Image), `<ref_image_0>` (FLUX 3 Klein), `image 1`. */
  reference: string
  style: PromptStyle
}

/** MiniMax H3 Image's own tags (its engine doc's Edit usage): the picture changed is <Picture 1>, a whole description of the result. */
const H3_IMAGE = 'minimax-h3-image'

/**
 * The way `engine` names the picture an edit starts from, after lib/image-inference/edit-style.ts (Qwen-Image 2.1 Edit "image 1",
 * FLUX 3 Klein `<ref_image_0>` in a whole caption, Fibo `<image_1>`) and MiniMax H3 Image's `<Picture 1>` in a whole caption.
 */
export function editWordsOf(engine: string, style: PromptStyle): EditWords {
  if (engine === H3_IMAGE) return { form: 'caption', reference: '<Picture 1>', style }
  const edit = editStyleOf(engine)
  return { form: edit === 'caption' ? 'caption' : 'instruction', reference: pictureName(edit, 0), style }
}

/**
 * The portrait: a head-and-shoulders close-up of the same character as the body picture, edited from it, so the face has enough
 * pixels for its texture and for measuring its shapes. Positive words only (edits take no negative prompt), the adult clause
 * exactly as in the body's words. It is bald as the body picture is: the head ring, the skeleton, the skin and the paint read it,
 * and none of them is given hair. `traits` (`headTraits`) are the brief's own words for the head, said again: an edit reading a
 * face a hundred pixels wide drew an orc without his tusks and an alien with human eyes. `look` is the brief's style, said again
 * with the render sentence: without it the edit drew a photographed, older face from a stylised body picture.
 * `frame` 'hair' is the hair picture instead, the one picture with hair, which only the hair model reads: the same words with the
 * head, the shoulders and the top of the chest in the frame and the brief's `hair` (`hairOf`) put on the bald head, drawn exactly as
 * described and shown whole, the face kept clear of it. A brief that describes no hair, or a bald head, has no hair picture.
 */
export function portraitWords(edit: EditWords, hair?: Hair, traits: readonly string[] = [], look = '', frame: 'face' | 'hair' = 'face'): string {
  const ref = edit.reference
  // the brief's hair, drawn only in the hair picture
  const described = frame === 'hair' && hair && !hair.bald && hair.words ? hair.words : null
  const long = Boolean(described) && !hair!.close
  const clear = described ? (/\b(fringe|bangs)\b/i.test(described) ? 'both eyes and both cheeks clear of hair' : 'the forehead, both eyes and both cheeks clear of hair') : ''
  if (edit.style !== 'prose') {
    return [
      `the same character as in ${ref}`, 'same face', ...traits,
      ...described ? [described, `hair styled as described`, clear] : ['completely bald, the same smooth bare scalp, eyebrows and eyelashes kept'], 'same skin',
      `same art style and rendering as ${ref}`, ...look.trim() ? [strip(look)] : [], strip(RENDER),
      ...frame === 'hair'
        ? ['head and shoulders portrait', 'the head in the upper half of the picture', 'the shoulders and the top of the chest in the frame',
          ...described ? [long ? 'the whole hairstyle inside the picture, the hair falling freely over the shoulders' : 'the whole hairstyle and its hairline inside the picture'] : []]
        : ['head and shoulders close-up', 'the whole head inside the picture', 'face centred', 'face fills about 60% of the picture height'],
      'straight front view at eye level',
      'neutral expression', 'mouth closed', 'eyes open looking at the camera', 'bare shoulders',
      'even soft light with soft gentle shadows', 'plain background',
    ].join(', ')
  }
  const same = described ? `the same face and the same skin as the character in ${ref}.` : `the same face, the same bald head and the same skin as the character in ${ref}.`
  const kind = frame === 'hair' ? 'head-and-shoulders portrait' : 'head-and-shoulders close-up portrait'
  const opening = edit.form === 'caption'
    ? `A ${kind} of the same character as in ${ref}, with ${same}`
    : `Make a ${kind} of the same character as in ${ref}. Keep ${same}`
  const hairLine = described
    ? (edit.form === 'caption' ? `The character has ${described}, styled exactly as described, ${clear}.` : `Give the character ${described}, styled exactly as described, ${clear}.`)
    : (edit.form === 'caption'
      ? 'The head is completely bald: a smooth bare scalp, both ears bare; the eyebrows and the eyelashes are there.'
      : 'Keep the head completely bald: the scalp smooth and bare, both ears bare, the eyebrows and the eyelashes as they are.')
  // the brief's own words for the head: at the body picture's size its face cannot show them
  const traitLine = !traits.length ? '' : edit.form === 'caption'
    ? `The character has ${traits.join(', ')}.`
    : `Draw the head exactly as described: ${traits.join(', ')}.`
  // the look said again: an edit told only "the same character" drew a photographed face from a stylised body picture
  const lookLine = `The portrait is drawn in the same art style and with the same rendering as ${ref}${look.trim() ? `: ${strip(look)}` : ''}. ${RENDER}`
  const framing = frame === 'hair'
    ? ['The head, the shoulders and the top of the chest are in the frame, the head in the upper half of the picture.',
      !described ? '' : long ? 'The hair is shown whole, as far as the picture reaches: all of it worn loose, falling freely over the shoulders.'
        : 'The hair is shown whole: the whole head and its hairline are inside the picture.']
    : ['The face is centred and fills about 60% of the picture\'s height, the whole head and the top of the shoulders in the frame.']
  return [
    opening, traitLine, hairLine, lookLine,
    ...framing,
    'Straight front view at eye level.',
    'Neutral expression, mouth closed, eyes open looking at the camera.',
    'Bare shoulders.',
    'Even, soft light with soft gentle shadows.',
    'Plain background.',
  ].filter(Boolean).join(' ')
}

const STOP_WORDS = /\b(stop|halt|cancel|abort|kill)\b/gi
const NOT_BEFORE = /\b(?:don'?t|do not|never|no|without)\W+(?:\w+\W+)?$/i
/** Whether the user's own words ask for work to be stopped ("stop the sculpt", "cancel it"; not "do not stop"). Bit's stop tool acts only then. */
export function asksToStop(text: string): boolean {
  for (const match of text.matchAll(STOP_WORDS)) if (!NOT_BEFORE.test(text.slice(Math.max(0, match.index - 24), match.index))) return true
  return false
}

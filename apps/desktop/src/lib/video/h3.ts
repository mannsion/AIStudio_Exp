import type { H3Aspect, H3Clip, H3Task, H3Words } from './types'

/**
 * MiniMax H3's rules as pure code, shared by Scratch and Scripts (client and server) and Bit: the frame grid, the
 * canvas, which checkpoint a clip needs, what keeps a clip from rendering (`h3Problems`, in plain sentences) and the camera
 * vocabulary.
 */

/** H3 renders 24 fps, 17k+5 frames, multiples of 32; it was trained on about 5-15 s and takes 4-15. */
export const H3_FPS = 24
export const H3_SECONDS = { min: 4, max: 15, default: 5 } as const
/** The most pixels one frame may have (768 × 1344). */
export const H3_MAX_PIXELS = 768 * 1344
export const H3_MULTIPLE = 32
/** The short edge a canvas starts from. */
export const H3_SHORT_EDGE = 768
/** The long edge of the full canvas (16:9 is 1344×768) and of the Fast one (16:9 is 1216×704: fewer VAE tiles, about 15% faster). */
export const H3_FULL_EDGE = 1344
export const H3_FAST_EDGE = 1216
/** What one clip takes: guide pictures, reference pictures, videos and audio clips (twelve files in all), and the length a reference video or audio clip may have. */
export const H3_LIMITS = { guides: 8, pictures: 9, videos: 3, audios: 3, files: 12, mediaSeconds: { min: 2, max: 15 } } as const
/** A continued clip opens with the last 22 frames of the one before it. */
export const H3_CONTINUE_FRAMES = 22
/**
 * How much of the clip before a reference-model clip gets as its reference video: its last 124 frames (about 5 s). A whole
 * 15 s take is thousands of tokens more for the text encoder, which then runs out of memory on a 24 GB card.
 */
export const H3_REFERENCE_FRAMES = 124

/** A clip's seconds, kept within what H3 renders. */
const clampSeconds = (seconds: number) => Math.min(H3_SECONDS.max, Math.max(H3_SECONDS.min, Number.isFinite(seconds) ? seconds : H3_SECONDS.default))

/** H3's frame count for a clip: the length at 24 fps, rounded up to its 17k+5 grid (5 s is 124 frames, 4 s 107, 15 s 362). */
export function h3Frames(seconds: number, maxFrames?: number): number {
  const wanted = Math.max(5, Math.round(clampSeconds(seconds) * H3_FPS))
  const frames = wanted + ((5 - (wanted % 17)) + 17) % 17
  return maxFrames && Number.isFinite(maxFrames) ? Math.min(frames, h3TailFrames(maxFrames)) : frames
}

/** The length of a frame count in seconds (124 frames are 5.1667 s). */
export const h3SecondsOf = (frames: number) => frames / H3_FPS

/** The longest clip on the frame grid: 15 s is 362 frames, 15.08 s (a length snapped to the grid lands there). */
const LONGEST = h3SecondsOf(h3Frames(H3_SECONDS.max))

/**
 * A reference video's frame count on H3's grid: the most 17k+5 frames within `frames` (at least 5). The model trims a reference
 * to that grid from its end, so a tail cut to it keeps its very last frame.
 */
export function h3TailFrames(frames: number): number {
  const whole = Math.max(5, Math.floor(Number.isFinite(frames) ? frames : 5))
  return whole - ((whole - 5) % 17)
}

/** The frame a picture or audio pinned at `at` seconds lands on: the last frame for `at` at or after the end, else its time at 24 fps, within the clip. */
export function h3GuideFrame(at: number, seconds: number): number {
  const frames = h3Frames(seconds)
  if (at >= clampSeconds(seconds)) return frames - 1
  return Math.min(frames - 1, Math.max(0, Math.round(at * H3_FPS)))
}

// rounded down; the tiny allowance keeps 768 × 4/3 at 1024 instead of 992 (4/3 is a hair under in floating point)
const snap = (pixels: number) => Math.max(H3_MULTIPLE, Math.floor(pixels / H3_MULTIPLE + 1e-9) * H3_MULTIPLE)

const ASPECTS: Record<Exclude<H3Aspect, 'auto'>, number> = { '16:9': 16 / 9, '9:16': 9 / 16, '1:1': 1, '4:3': 4 / 3, '3:4': 3 / 4, '21:9': 21 / 9, '2:3': 2 / 3, '3:2': 3 / 2 }

/** The aspects H3 has a canvas for, in the order size pickers list them. */
export const H3_CANVAS_ASPECTS = ['16:9', '9:16', '1:1', '4:3', '3:4', '3:2', '2:3', '21:9'] as const satisfies readonly Exclude<H3Aspect, 'auto'>[]

/**
 * The canvas for an aspect: the short edge 768, the long edge in multiples of 32 (rounded down) and the area within the cap
 * (16:9 is 1344×768, 9:16 768×1344, 4:3 1024×768); a ratio that would pass the cap shrinks the short edge until it fits
 * (21:9 is 1472×640) and a square uses the largest one the cap allows (992×992: 1024² is over). `auto` follows the picture's
 * ratio, else 16:9. `longEdge` under 1344 (`H3_FAST_EDGE`, 1216) makes the Fast canvas: 16:9 is 1216×704, 9:16 704×1216.
 */
export function h3Canvas(aspect: H3Aspect, picture?: { width: number; height: number } | null, longEdge?: number | null): { width: number; height: number } {
  const ratio = aspect === 'auto'
    ? (picture && picture.width > 0 && picture.height > 0 ? picture.width / picture.height : ASPECTS['16:9'])
    : ASPECTS[aspect]
  const wide = ratio >= 1
  const long = wide ? ratio : 1 / ratio
  const oriented = (edge: number, short: number) => wide ? { width: edge, height: short } : { width: short, height: edge }
  if (longEdge && longEdge > 0 && longEdge < H3_FULL_EDGE) {
    // the Fast canvas: the long edge at most `longEdge`, the area at most that of 16:9 at it (1216×704); the short edge rounds up
    const up = (pixels: number) => Math.max(H3_MULTIPLE, Math.ceil(pixels / H3_MULTIPLE - 1e-9) * H3_MULTIPLE)
    const budget = snap(longEdge) * up(snap(longEdge) / ASPECTS['16:9'])
    for (let edge = Math.min(snap(longEdge), snap(Math.sqrt(budget * long))); edge > H3_MULTIPLE; edge -= H3_MULTIPLE) {
      const short = Math.min(H3_SHORT_EDGE, up(edge / long))
      if (short * edge <= H3_MAX_PIXELS) return oriented(edge, short)
    }
    return { width: H3_MULTIPLE, height: H3_MULTIPLE }
  }
  let short = long <= 1.05 ? snap(Math.sqrt(H3_MAX_PIXELS / long)) : H3_SHORT_EDGE
  for (; short > H3_MULTIPLE; short -= H3_MULTIPLE) {
    const edge = snap(short * long)
    if (short * edge <= H3_MAX_PIXELS) return oriented(edge, short)
  }
  return { width: H3_MULTIPLE, height: H3_MULTIPLE }
}

/** A custom size made valid: each side snapped to 32 and the area brought within the cap, the ratio kept. */
export function h3FitSize(size: { width: number; height: number }): { width: number; height: number } {
  const width = Math.max(H3_MULTIPLE, Math.round(size.width / H3_MULTIPLE) * H3_MULTIPLE)
  const height = Math.max(H3_MULTIPLE, Math.round(size.height / H3_MULTIPLE) * H3_MULTIPLE)
  if (width * height <= H3_MAX_PIXELS) return { width, height }
  const scale = Math.sqrt(H3_MAX_PIXELS / (width * height))
  return { width: snap(width * scale), height: snap(height * scale) }
}

/** Which checkpoint a clip needs: the reference model as soon as it has reference pictures, videos or audio, else the first/last-frame model. */
export function h3TaskOf(parts: Pick<H3Clip, 'pictures' | 'videos' | 'audios'>): H3Task {
  return parts.pictures.length || parts.videos.length || parts.audios.length ? 'references' : 'frames'
}

/** A clip with nothing in it but its task, length and canvas (a run from words alone, or the base a caller fills). */
export function h3Clip(task: H3Task, seconds: number, size: { width: number; height: number }): H3Clip {
  return { task, seconds, width: size.width, height: size.height, first: null, last: null, guides: [], continueFrom: null, audioAt: null, pictures: [], videos: [], audios: [], control: null }
}

const TAG = /\{\{\s*([^{}]+?)\s*\}\}/g

/** The `{{tags}}` of some text, trimmed. */
export function h3Tags(text: string): string[] {
  return [...text.matchAll(TAG)].map((match) => match[1]!.trim())
}

const count = (n: number, noun: string) => `${n} ${noun}${n === 1 ? '' : 's'}`

/**
 * What keeps a clip from rendering, as plain sentences the page and Bit show as they are (empty: it can render). Checks the
 * counts H3 takes, references mixed with an exact frame, guides outside the clip, a control with nothing to follow, words
 * that say nothing, shots and lines that sit outside the clip, and `{{tags}}` that name no reference picture.
 */
export function h3Problems(clip: H3Clip, words: H3Words): string[] {
  const problems: string[] = []
  const { pictures, videos, audios } = clip
  if (!Number.isFinite(clip.seconds) || clip.seconds < H3_SECONDS.min || clip.seconds > LONGEST + 1e-6) problems.push(`A clip runs ${H3_SECONDS.min} to ${H3_SECONDS.max} seconds: ${Number.isFinite(clip.seconds) ? `${clip.seconds} s is outside that` : 'its length is not a number'}.`)
  if (pictures.length > H3_LIMITS.pictures) problems.push(`A clip takes at most ${count(H3_LIMITS.pictures, 'reference picture')}: it has ${pictures.length}.`)
  if (videos.length > H3_LIMITS.videos) problems.push(`A clip takes at most ${count(H3_LIMITS.videos, 'reference video')}: it has ${videos.length}.`)
  if (audios.length > H3_LIMITS.audios) problems.push(`A clip takes at most ${count(H3_LIMITS.audios, 'reference audio clip')}: it has ${audios.length}.`)
  if (clip.guides.length > H3_LIMITS.guides) problems.push(`A clip takes at most ${count(H3_LIMITS.guides, 'guide picture')}: it has ${clip.guides.length}.`)
  const files = pictures.length + videos.length + audios.length
  if (files > H3_LIMITS.files) problems.push(`A clip takes at most ${H3_LIMITS.files} reference files in all: it has ${files}.`)

  // the reference model cannot hold an exact picture: a frame pinned at 0 holds for that frame and the model cuts to its own
  // framing on the next; a continued clip holds (its last 22 frames pinned at 0, best beside the same clip as a reference video)
  if (h3TaskOf(clip) === 'references') {
    const held = [clip.first ? 'an exact first frame' : '', clip.last ? 'an exact last frame' : ''].filter(Boolean)
    if (held.length) problems.push(`The reference model cannot hold an exact frame: this clip has ${held.join(' and ')} beside its reference pictures, videos or audio. Move the picture into the cast ("starts from it") or take the references out.`)
  }

  for (const [index, guide] of clip.guides.entries()) {
    if (!Number.isFinite(guide.at) || guide.at < 0 || guide.at > clip.seconds) problems.push(`Guide ${index + 1} sits at ${guide.at} s, outside the clip (0 to ${clip.seconds} s).`)
  }
  if (clip.audioAt && (!Number.isFinite(clip.audioAt.at) || clip.audioAt.at < 0 || clip.audioAt.at >= clip.seconds)) problems.push(`The audio clip starts at ${clip.audioAt.at} s, outside the clip (0 to ${clip.seconds} s).`)

  const control = clip.control
  if (control) {
    if (control.type === 'inpaint') {
      if (!control.mask) problems.push('Inpaint needs a mask: the white of the mask is what is regenerated.')
      if (!control.source.key) problems.push('Inpaint needs the video it works on.')
    } else if (control.source.kind === 'video' && !control.source.key) {
      problems.push('The control needs a video to follow.')
    } else if (control.source.kind === 'rig' && !control.source.rig.keys.length) {
      problems.push('The pose rig has no poses yet: add at least one.')
    }
  }

  if (!words.raw?.trim()) {
    if (!words.shots.some((shot) => shot.text.trim())) problems.push('Say what happens: write the first shot (or edit the prompt itself).')
    for (const [index, shot] of words.shots.entries()) {
      if (index > 0 && shot.at >= clip.seconds) problems.push(`Shot ${index + 1} cuts in at ${shot.at} s, after the ${clip.seconds} s clip ends.`)
    }
    for (const [index, line] of words.lines.entries()) {
      if (line.shot < 1 || line.shot > words.shots.length) problems.push(`Dialogue line ${index + 1} is in shot ${line.shot}, but the clip has ${count(words.shots.length, 'shot')}.`)
      if (!line.words.trim()) problems.push(`Dialogue line ${index + 1} has no words.`)
    }
    // tags are resolved against the cast
    const names = new Set(pictures.map((picture) => picture.name.trim().toLowerCase()))
    const texts = [words.style, words.soundscape, words.music, words.summary, ...words.shots.map((shot) => shot.text)]
    const unknown = new Set<string>()
    for (const tag of texts.flatMap(h3Tags)) if (!names.has(tag.toLowerCase())) unknown.add(tag)
    for (const tag of unknown) problems.push(`"{{${tag}}}" names nothing in this clip: use the exact name of a reference picture.`)
  }
  return problems
}

/** How fast people speak in a clip (our own measurement; no MiniMax source gives it; the official example reaches 3.5): words a second, with room to breathe. */
export const H3_WORDS_PER_SECOND = 2.5

/** The words a clip's lines say, all of them. */
export function h3SpokenWords(words: Pick<H3Words, 'lines'>): number {
  return words.lines.reduce((sum, line) => sum + (line.words.trim() ? line.words.trim().split(/\s+/).length : 0), 0)
}

/**
 * The most words a clip's lines should say: 2.5 a second, less a quiet second before the first line (two on a continued clip,
 * whose first second replays the clip before it) and one after the last, so no word lands in the clip's final second.
 */
export function h3SpeechBudget(seconds: number, continued: boolean): number {
  return Math.max(0, Math.floor((clampSeconds(seconds) - (continued ? 2 : 1) - 1) * H3_WORDS_PER_SECOND))
}

/** Spoken words in quotes after a verb of speech ("she says "Run!""): H3 draws quoted speech as subtitles. */
const QUOTED_SPEECH = /\b(?:says?|said|asks?|asked|shouts?|shouted|whispers?|whispered|yells?|yelled|repl(?:y|ies|ied)|mutters?|muttered|answers?|answered|screams?|screamed|exclaims?|exclaimed|sings?|sang)\b[^"“\n]{0,40}["“][^"”]{3,}["”]/i

/** "no" or "without" and a thing that should be absent: H3 has no negative prompt, so the thing named comes in. */
const NEGATIVE = /\b(?:no|without)\s+(?:music|score|soundtrack|subtitles?|captions?|text|lettering|dialogue|speech|talking|voices?|narration|people|crowd|sound)\b/i
/** "the man from {{Name}}": a picture prompt's way of pointing at a subject. */
const ARTICLE_FROM_TAG = /\b(?:the|a|an)\s+[^{}.,;:!?]{1,40}?\s+from\s+\{\{\s*([^{}]+?)\s*\}\}/i
/** Wording that belongs to a picture prompt, not a video one. */
const PICTURE_WORDING = /\bone person only\b|\bappears? only once\b/i

/** Words that make one sound faint or distant. */
const FAINT_WORD = /\b(faint(?:ly)?|distant|far(?:-off| off)?|soft(?:ly)?|quiet(?:ly)?|thin|muffled|hushed|barely|gentle|gently|small|tiny|low murmur|murmur(?:s|ing|ed)?|whisper(?:s|ed|ing)?)\b/i
/** Words that put one sound up front: close, loud or clear. */
const CLEAR_WORD = /\b(close|nearby|loud(?:ly)?|clear(?:ly)?|crisp|sharp|heavy|deep|booming|roar(?:s|ing)?|crash(?:es|ing)?|thunder\w*|pounding|blaring|rumbl\w*|slam\w*|bang(?:s|ing)?|punch\w*|full|rich|swell(?:s|ing)?|soaring)\b/i

/**
 * Whether the soundscape is only faint, distant sounds: split at sentences, semicolons, commas and "and", most of its sounds say
 * faint, distant, soft, thin, small and the like, and none says close, loud or clear. Measured on a test production, a shot whose
 * soundscape was nothing but faint sounds came out about 5 dB under the shots around it and read as silent between them: one
 * close, clear sound anchors the mix. An empty soundscape is not faint: the other warnings cover it.
 */
export function faintSoundscape(soundscape: string): boolean {
  const sounds = soundscape.split(/[.;,!?]+|\band\b/i).map((sound) => sound.trim()).filter(Boolean)
  if (!sounds.length || sounds.some((sound) => CLEAR_WORD.test(sound))) return false
  return sounds.filter((sound) => FAINT_WORD.test(sound)).length * 2 > sounds.length
}

/** Words that describe a voice itself rather than what it says: whose voice, where it comes from, chatter going on. */
const VOICE_SOURCE = /\b(?:(?:her|his|their|its|my|your|a|the)\s+voice|voices?\s+(?:coming|crackl\w*|over|on|through|from|fill\w*)|over\s+the\s+(?:radio|comms?|intercom|speakers?|pa|tannoy|loudspeakers?)|(?:radio|comms?|intercom|crew)\s+chatter|chatter(?:ing|s)?)\b/i
/** Words that make someone speak without giving the words. */
const SPEECH_ACT = /\b(?:talk(?:s|ing|ed)?(?:\s+(?:to|with|into|over))?|speak(?:s|ing)\s+(?:to|into|with|over)|shout(?:s|ing|ed)?\s+(?:orders?|at|to|into|over)|yell(?:s|ing|ed)?|calls?\s+out|calling\s+out|announc(?:es|ing)|barks?\s+(?:an?\s+)?orders?|gives?\s+(?:an?\s+)?orders?|reads?\s+out)\b/i

/**
 * A voice described without its words, in a camera shot's text or a line's action ("her voice coming over the hangar
 * speakers", "radio chatter", "shouting orders"): measured on a test production, H3 played gibberish speech for the described
 * voice before the real line. What is said goes in a line; an action is what the body does. The first one found, else null.
 */
export function describedSpeech(words: { shots: readonly { text: string }[]; lines: readonly { action?: string | null }[] }): { where: string; text: string } | null {
  for (const [index, line] of words.lines.entries()) {
    const found = VOICE_SOURCE.exec(line.action ?? '')?.[0]
    if (found) return { where: `line ${index + 1}'s action`, text: found }
  }
  for (const [index, shot] of words.shots.entries()) {
    const found = (VOICE_SOURCE.exec(shot.text) ?? SPEECH_ACT.exec(shot.text))?.[0]
    if (found) return { where: `shot ${index + 1}`, text: found }
  }
  return null
}

/** The languages H3 speaks stably (its README: "Stable support for 11 languages"); a line in another one is not promised to come out. */
export const H3_LANGUAGES: readonly string[] = ['Arabic', 'Chinese', 'English', 'French', 'German', 'Italian', 'Japanese', 'Korean', 'Portuguese', 'Russian', 'Spanish']

/**
 * Sixty common characters that exist only in traditional Chinese: each has a different simplified form (們 is 们, 這 is 这). H3
 * reads simplified (a traditional line measured 0.667 word accuracy against 1.000 for the simplified one, research §4.2a).
 */
const TRADITIONAL_ONLY = new Set([...'們這個說為來時會國學對開關門問間見東車長書認語點經還進過發現後從將種無獨電實應當總體頭愛議記話農圖題陽歷歲幾處樂紅線熱網'])
/** Words that name a mood: a music field of only moods names nothing H3 can play (plan §2.12, research §3.9). */
const MUSIC_MOOD = /\b(sad|sorrowful|tense|tension|eerie|creepy|happy|cheerful|joyful|joyous|scary|frightening|romantic|melancholy|melancholic|hopeful|dramatic|ominous|uplifting|triumphant|peaceful|serene|haunting|nostalgic|mysterious|suspenseful|menacing|tender|anxious|whimsical|dreamy|playful|emotional|intense|epic|bittersweet|lonely|somber|sombre|gloomy|exciting|thrilling|relaxing)\b/i
/** Words that name what plays (instruments, genres, tempo, structure): with one of them a music field is more than a mood. */
const MUSIC_WORD = /\b(piano|strings?|synths?|synthesi[sz]ers?|drums?|score|theme|melody|melodies|ambient|orchestra|orchestral|guitars?|beats?|bass|pads?|choir|violins?|cellos?|jazz|rock|electronic|acoustic|horns?|flutes?|harps?|harpsichord|organs?|brass|percussion|tempo|bpm|rhythm|pulse|chords?|vocals?|singing|trumpets?|saxophones?|sax|clarinets?|banjo|ukulele|techno|pop|metal|blues|folk|classical|lo-?fi|hip[- ]hop|soundtrack|songs?|bells?)\b/i
const NUMBER_WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']

/**
 * What may make a clip worse though it renders, as plain sentences the page and Bit show (empty: nothing): lines that say more
 * than the clip holds (a line marked `cutoff` is not counted: it closes with its token), spoken words in quotes inside a shot, and
 * lines over a soundscape left empty (it reads as total silence, and speech over silence comes out mumbled), words that name what
 * should be absent (H3 has no negative prompt, so they bring it in), picture-prompt wording in a shot ("the man from {{Name}}",
 * "one person only"), two camera moves in one shot, a music field that names only a mood, and a line in a language H3 does not
 * speak stably or in traditional Chinese. Nothing for a prompt written by hand.
 */
export function h3Warnings(clip: Pick<H3Clip, 'seconds' | 'continueFrom'>, words: H3Words): string[] {
  if (words.raw !== null && words.raw.trim() !== '') return []
  const warnings: string[] = []
  const spoken = h3SpokenWords(words)
  const continued = Boolean(clip.continueFrom)
  const budget = h3SpeechBudget(clip.seconds, continued)
  const counted = h3SpokenWords({ lines: words.lines.filter((line) => !line.cutoff) })
  if (counted > budget) warnings.push(`The lines say ${counted} words: a ${Math.round(clampSeconds(clip.seconds))} s clip holds about ${budget} (${H3_WORDS_PER_SECOND} a second, a quiet ${continued ? 'two seconds at the start, where the clip before replays,' : 'second at the start'} and one at the end) (our measurement: ${H3_WORDS_PER_SECOND} words a second; the official example reaches 3.5). Cut words, or give a line to the next row.`)
  for (const [index, shot] of words.shots.entries()) {
    if (QUOTED_SPEECH.test(shot.text)) warnings.push(`Shot ${index + 1} has spoken words in quotes: H3 draws quoted speech as subtitles. Give the words to a line instead.`)
  }
  if (spoken > 0 && !words.soundscape.trim()) warnings.push('The clip has lines but no soundscape: an empty one reads as total silence, and speech over silence comes out mumbled. Write the room\'s sound.')
  if (words.soundscape.trim() && faintSoundscape(words.soundscape)) warnings.push('The soundscape is only faint, distant sounds: it comes out nearly silent. Give it at least one close, clear sound.')
  const voiced = describedSpeech(words)
  if (voiced) warnings.push(`${voiced.where.charAt(0).toUpperCase()}${voiced.where.slice(1)} describes a voice without its words ("${voiced.text}"): H3 plays gibberish speech for it. Give the words to a line, and keep the action to what the body does.`)
  // a camera shot names one move (H3 follows one per shot); shot 1 also carries the blocking's own camera sentences
  for (const [index, shot] of words.shots.entries()) {
    const text = index === 0 ? [...(words.blocking?.sentences ?? []), shot.text].join('. ') : shot.text
    const moves = cameraWordsIn(text)
    if (moves.length > 1) warnings.push(`Shot ${index + 1} names ${NUMBER_WORDS[moves.length] ?? moves.length} camera moves (${moves.map((move) => move.found).join(', ')}): H3 follows one move per shot; keep one.`)
  }
  // a music field says what plays: one with only a mood word in it gives H3 nothing it can play
  const music = words.music.trim()
  const mood = music && !MUSIC_WORD.test(music) ? MUSIC_MOOD.exec(music)?.[0] : undefined
  if (mood) warnings.push(`The music names a mood (${mood.toLowerCase()}): H3 reads instruments, tempo and genre; say what plays.`)
  for (const [index, line] of words.lines.entries()) {
    if (!line.words.trim()) continue
    const language = (line.language ?? '').trim()
    if (language && !H3_LANGUAGES.some((item) => item.toLowerCase() === language.toLowerCase())) warnings.push(`Line ${index + 1} is in ${language}: H3 speaks ${H3_LANGUAGES.length} languages stably (${H3_LANGUAGES.join(', ')}); other languages vary.`)
    const traditional = /chinese/i.test(language) ? [...new Set([...line.words].filter((char) => TRADITIONAL_ONLY.has(char)))] : []
    if (traditional.length) warnings.push(`Line ${index + 1} is Chinese and uses traditional characters (${traditional.join(' ')}): Chinese must be simplified.`)
  }
  const negated = (where: string, text: string, tail = '') => {
    const match = NEGATIVE.exec(text)?.[0]
    if (match) warnings.push(`${where} says "${match}": H3 has no negative prompt, so naming a thing can bring it in. Say what is there instead.${tail}`)
  }
  negated('The style', words.style)
  negated('The soundscape', words.soundscape)
  negated('The music', words.music, ' Leave the music empty for none.')
  for (const [index, shot] of words.shots.entries()) negated(`Shot ${index + 1}`, shot.text)
  for (const [index, shot] of words.shots.entries()) {
    const article = ARTICLE_FROM_TAG.exec(shot.text)
    if (article) warnings.push(`Shot ${index + 1} writes "${article[0]}": in a video prompt the tag is the subject itself ("{{${article[1]}}} climbs the stair"), never "the … from {{${article[1]}}}".`)
    const wording = PICTURE_WORDING.exec(shot.text)?.[0]
    if (wording) warnings.push(`Shot ${index + 1} says "${wording}": that is picture-prompt wording; H3 needs none.`)
  }
  return warnings
}

/** H3's camera vocabulary (MiniMax's prompt guide): the moves, how far, how fast. */
export const H3_CAMERA = {
  moves: [
    'Zoom In', 'Zoom Out', 'Push In', 'Pull Out', 'Pan Left', 'Pan Right', 'Truck Left', 'Truck Right', 'Tilt Up', 'Tilt Down', 'Pedestal Up', 'Pedestal Down',
    'Arc Shot', 'Tracking Shot', 'Static Shot', 'Shake Slightly', 'Shake Strongly', 'POV', 'Roll Clockwise', 'Roll Counterclockwise',
  ],
  amplitudes: ['small', 'large'],
  speeds: ['slow', 'fast'],
} as const

export type H3CameraMove = (typeof H3_CAMERA.moves)[number]

/** Each move as the verb of a sentence about the camera. */
const CAMERA_VERBS: Record<H3CameraMove, string> = {
  'Zoom In': 'zooms in', 'Zoom Out': 'zooms out', 'Push In': 'pushes in', 'Pull Out': 'pulls out', 'Pan Left': 'pans left', 'Pan Right': 'pans right',
  'Truck Left': 'trucks left', 'Truck Right': 'trucks right', 'Tilt Up': 'tilts up', 'Tilt Down': 'tilts down', 'Pedestal Up': 'pedestals up', 'Pedestal Down': 'pedestals down',
  'Arc Shot': 'arcs around the subject', 'Tracking Shot': 'tracks the subject', 'Static Shot': 'holds still', 'Shake Slightly': 'shakes slightly', 'Shake Strongly': 'shakes strongly',
  POV: 'takes the subject\'s point of view', 'Roll Clockwise': 'rolls clockwise', 'Roll Counterclockwise': 'rolls counterclockwise',
}

/** Moves that have no amplitude to speak of (held, shaking, a point of view). */
const NO_AMPLITUDE = new Set<H3CameraMove>(['Static Shot', 'Shake Slightly', 'Shake Strongly', 'POV'])

/** A camera move as a sentence in MiniMax's style: "The camera pushes in with small amplitude at slow speed." */
export function cameraPhrase(move: H3CameraMove, amplitude?: (typeof H3_CAMERA.amplitudes)[number] | null, speed?: (typeof H3_CAMERA.speeds)[number] | null): string {
  const size = amplitude && !NO_AMPLITUDE.has(move) ? ` with ${amplitude} amplitude` : ''
  const pace = speed ? ` at ${speed} speed` : ''
  return `The camera ${CAMERA_VERBS[move]}${size}${pace}.`
}

const CAMERA_MOVE_START = new RegExp(`^The camera (?:${Object.values(CAMERA_VERBS).join('|')})\\b`)
/** Whether a sentence is a camera move as `cameraPhrase` writes it ("The camera pushes in with small amplitude at slow speed."). */
export const isCameraMoveSentence = (sentence: string) => CAMERA_MOVE_START.test(sentence.trim())

/** Camera words: a sentence with one is about the camera, so a guarded word in it can be read as a move. */
const CAMERA_WORD = /\b(?:camera|cam|shot|frame|lens|pov)\b/i

/**
 * How a phrase is checked against its sentence (`guard`). `bare`: an everyday noun or adjective ("pan" as a cooking pan, "track"
 * as a path, "truck", "orbit", "static") counts only in a sentence that says camera, cam, shot, frame, lens or POV. `pull`: "pull
 * out" and "pull back" are ordinary actions too, so they count in such a sentence or when nothing but punctuation follows them
 * ("…then pulls out."). `push`: "push in" counts unless an object noun phrase follows it ("pushes in the door"), and then only in
 * such a sentence. A phrase without a guard counts on its own.
 */
type CameraGuard = 'bare' | 'pull' | 'push'

/** Nothing but punctuation and spaces after a phrase: the phrase ends its sentence. */
const PUNCTUATION_ONLY = /^[\s\p{P}]*$/u
/** An object noun phrase straight after a verb: a determiner, a possessive or an object pronoun ("pushes in the door"). */
const OBJECT_AFTER = /^\s+(?:the|a|an|his|her|their|its|my|your|our|this|that|these|those|some|every|each|no|any|him|them|it|me|us|you)\b/i

/** Whether a phrase counts in its sentence, given whether the sentence names the camera and the words after the phrase. */
function guardPasses(guard: CameraGuard | undefined, camera: boolean, after: string): boolean {
  if (guard === 'bare') return camera
  if (guard === 'pull') return camera || PUNCTUATION_ONLY.test(after)
  if (guard === 'push') return camera || !OBJECT_AFTER.test(after)
  return true
}

/**
 * The camera phrases prose uses, each mapped to H3's table. Most count on their own: a verb with its direction ("pushes in",
 * "pans left", "tilts up", "dollies in"), a zoom or dolly, a named move ("tracking shot", "handheld", "POV") or a camera subject
 * ("the camera holds still"). A span a phrase took is not read again by a later one: the order is the precedence.
 */
const CAMERA_PHRASES: readonly { pattern: RegExp; move: (found: string) => H3CameraMove; guard?: CameraGuard }[] = [
  { pattern: /\bzoom(?:s|ed|ing)?[- ]in\b/gi, move: () => 'Zoom In' },
  { pattern: /\bzoom(?:s|ed|ing)?[- ]out\b/gi, move: () => 'Zoom Out' },
  { pattern: /\bdoll(?:y|ies|ied|ying)[- ]in\b/gi, move: () => 'Push In' },
  { pattern: /\bdoll(?:y|ies|ied|ying)[- ](?:out|back)\b/gi, move: () => 'Pull Out' },
  { pattern: /\bdoll(?:y|ies|ied|ying)[- ]left\b/gi, move: () => 'Truck Left' },
  { pattern: /\bdoll(?:y|ies|ied|ying)[- ]right\b/gi, move: () => 'Truck Right' },
  { pattern: /\btracking shot\b|\bfollow(?:ing)? shot\b|\b(?:camera|cam)\s+(?:\w+\s+)?(?:follows|tracks|tracking)\b/gi, move: () => 'Tracking Shot' },
  { pattern: /\barc shot\b/gi, move: () => 'Arc Shot' },
  { pattern: /\bstatic (?:camera|shot|frame|framing)\b|\blocked[- ]off\b|\b(?:camera|cam|shot|frame)\s+(?:\w+\s+)?(?:holds?|stays?|remains?)\s+(?:still|static)\b|\bholds? a static (?:shot|frame|camera)\b/gi, move: () => 'Static Shot' },
  { pattern: /\b(?:camera|cam)\s+(?:\w+\s+)?(?:shakes?|shaking)\s+(?:strongly|hard|violently)\b/gi, move: () => 'Shake Strongly' },
  { pattern: /\bhandheld\b|\bshaky (?:camera|cam|framing|shot)\b|\b(?:camera|cam)\s+(?:\w+\s+)?(?:shakes?|shaking)(?:\s+slightly)?\b/gi, move: () => 'Shake Slightly' },
  { pattern: /\bpov\b/gi, move: () => 'POV' },
  { pattern: /\b(?:camera|cam)\s+(?:\w+\s+)?rolls?(?:[- ](?:counter[- ]?)?clockwise)?\b|\brolls?[- ](?:counter[- ]?)?clockwise\b|\b(?:counter[- ]?)?clockwise[- ]roll\b/gi, move: (found) => (/counter/i.test(found) ? 'Roll Counterclockwise' : 'Roll Clockwise') },
  { pattern: /\bpull(?:s|ed|ing)?[- ](?:out|back)\b/gi, move: () => 'Pull Out', guard: 'pull' },
  { pattern: /\bpush(?:es|ed|ing)?[- ]in\b/gi, move: () => 'Push In', guard: 'push' },
  { pattern: /\bpan(?:s|ned|ning)[- ]left\b/gi, move: () => 'Pan Left' },
  { pattern: /\bpan(?:s|ned|ning)[- ]right\b/gi, move: () => 'Pan Right' },
  { pattern: /\btilt(?:s|ed|ing)?[- ]up\b/gi, move: () => 'Tilt Up' },
  { pattern: /\btilt(?:s|ed|ing)?[- ]down\b/gi, move: () => 'Tilt Down' },
  { pattern: /\bpan[- ]left\b/gi, move: () => 'Pan Left', guard: 'bare' },
  { pattern: /\bpan[- ]right\b/gi, move: () => 'Pan Right', guard: 'bare' },
  { pattern: /\btrucks?[- ]left\b|\btracks?[- ]left\b/gi, move: () => 'Truck Left', guard: 'bare' },
  { pattern: /\btrucks?[- ]right\b|\btracks?[- ]right\b/gi, move: () => 'Truck Right', guard: 'bare' },
  { pattern: /\b(?:pedestal(?:s|ed|ing)?|cranes?)[- ]up\b/gi, move: () => 'Pedestal Up', guard: 'bare' },
  { pattern: /\b(?:pedestal(?:s|ed|ing)?|cranes?)[- ]down\b/gi, move: () => 'Pedestal Down', guard: 'bare' },
  { pattern: /\b(?:orbit|arc)(?:s|ed|ing)?\b/gi, move: () => 'Arc Shot', guard: 'bare' },
  { pattern: /\bstatic\b|\bholds? still\b/gi, move: () => 'Static Shot', guard: 'bare' },
  { pattern: /\bpoint[- ]of[- ]view\b/gi, move: () => 'POV', guard: 'bare' },
]

/**
 * The camera moves prose names, mapped to H3's table: the move and the words that named it, each move once (its first mention),
 * in the order the text names them. "dolly in" and "push in" are both Push In; "dolly" and "crane" are not in H3's table, so they
 * map to the nearest move in it. A shot whose text names two moves gets a warning (`h3Warnings`).
 */
export function cameraWordsIn(text: string): { move: H3CameraMove; found: string }[] {
  const hits: { move: H3CameraMove; found: string; at: number }[] = []
  for (const sentence of text.matchAll(/[^.!?]+/g)) {
    const body = sentence[0]
    const offset = sentence.index ?? 0
    const camera = CAMERA_WORD.test(body)
    const taken = new Array<boolean>(body.length).fill(false)
    for (const phrase of CAMERA_PHRASES) {
      for (const match of body.matchAll(phrase.pattern)) {
        const start = match.index ?? 0
        const end = start + match[0].length
        // a span a stronger phrase took is not read again, and a match its guard turns down takes nothing
        if (taken.slice(start, end).some(Boolean) || !guardPasses(phrase.guard, camera, body.slice(end))) continue
        taken.fill(true, start, end)
        hits.push({ move: phrase.move(match[0]), found: match[0], at: offset + start })
      }
    }
  }
  const moves: { move: H3CameraMove; found: string }[] = []
  for (const hit of hits.sort((a, b) => a.at - b.at)) if (!moves.some((item) => item.move === hit.move)) moves.push({ move: hit.move, found: hit.found })
  return moves
}

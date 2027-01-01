import { h3Frames, h3SecondsOf, isCameraMoveSentence } from './h3'
import type { H3AudioRetention, H3Clip, H3Line, H3PinnedPictures, H3Retention, H3Staging, H3Words } from './types'

/**
 * The prompt one H3 clip sends, in MiniMax's own formats (their prompt guide; Scripts writes the other
 * of them and shares the pieces below). The `frames` task writes the base format: an optional alignment line for the exact
 * first/last pictures, `integrated_multimodal_description` (style first, then where everyone is, `[Shot 1] …`, later shots
 * `[Shot N] At MM:SS.mmm, the camera cuts to …`), `overall_soundscape` and `non_diegetic_music`. The `references` task writes the
 * six-section full-reference format (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description` and the two
 * sound sections), with the labels the Ref2VA encoder inserts itself (`<Picture N>`, `<Video N>`, `<Audio N>`). Both end on the
 * style embeddings' line (research §3.12: the only placement advice). `words.raw` is the user's own prompt and wins.
 */

/** Text as a sentence without its closing period (the writer adds it where one belongs). */
export const plainSentence = (text: string) => text.trim().replace(/[.\s]+$/, '')

/** A shot's text as its sentences, in order: a line's `after` counts them (`H3Line`). */
export const shotSentences = (text: string) => text.split(/(?<=[.!?])\s+/).map((sentence) => sentence.trim()).filter(Boolean)

/** A time as MiniMax writes it in shot headers: `MM:SS.mmm`. */
export function timeMark(seconds: number): string {
  const millis = Math.max(0, Math.round(seconds * 1000))
  const minutes = Math.floor(millis / 60_000)
  const rest = millis - minutes * 60_000
  return `${String(minutes).padStart(2, '0')}:${String(Math.floor(rest / 1000)).padStart(2, '0')}.${String(rest % 1000).padStart(3, '0')}`
}

/**
 * The line before the base format that aligns the exact pictures with the timeline: FL2VA (both), I2VA (the first) or L2VA
 * (the last); null with neither. `seconds` is the generation's length (frames / 24), written with two decimals; `lastShot` the
 * number of the clip's final shot, which a last picture belongs to (MiniMax's guide: "Picture 2 (from Shot N)").
 */
export function alignmentLine(has: { first: boolean; last: boolean }, seconds: number, lastShot = 1): string | null {
  const end = seconds.toFixed(2)
  if (has.first && has.last) return `How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot ${lastShot}) aligns with the ${end}-second mark of the target video.`
  if (has.first) return 'For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.'
  if (has.last) return `How the reference pictures align with the target video — <Picture 1> (from [Shot ${lastShot}]) aligns with the ${end}-second mark of the target video.`
  return null
}

/** The soundscape of a clip whose words give none: MiniMax's guide keeps N/A for silence the user asks for. */
export const QUIET_SOUNDSCAPE = 'Quiet room tone continues throughout.'

/** The base format's three fields; an empty soundscape reads the quiet room tone (N/A when `silent`), empty music N/A. `description` follows `integrated_multimodal_description: `. */
export function baseSections(parts: { description: string; sound: string; music: string; silent?: boolean }): string {
  return [
    `integrated_multimodal_description: ${parts.description}`,
    `overall_soundscape: ${parts.sound.trim() || (parts.silent ? 'N/A' : QUIET_SOUNDSCAPE)}`,
    `non_diegetic_music: ${parts.music.trim() || 'N/A'}`,
  ].join('\n\n')
}

/** The full-reference format: each section as `name:` and its text on the next line, a blank line between. */
export function namedSections(sections: readonly (readonly [string, string])[]): string {
  return sections.map(([name, text]) => `${name}:\n${text}`).join('\n\n')
}

/** The key under which `h3ReferenceLabels` lists a reference video's own soundtrack. */
export const h3VideoSoundKey = (videoKey: string) => `${videoKey}#audio`

/**
 * The labels the Ref2VA encoder gives a clip's references, by media key: pictures `<Picture 1..n>`, videos `<Video 1..n>`;
 * audio is numbered with each video's own soundtrack first (in video order, under `h3VideoSoundKey`), then the standalone
 * audio clips.
 */
export function h3ReferenceLabels(clip: Pick<H3Clip, 'pictures' | 'videos' | 'audios'>): Record<string, string> {
  const labels: Record<string, string> = {}
  for (const [index, picture] of clip.pictures.entries()) labels[picture.key] = `<Picture ${index + 1}>`
  for (const [index, video] of clip.videos.entries()) labels[video.key] = `<Video ${index + 1}>`
  let audio = 0
  for (const video of clip.videos) if (video.audio) labels[h3VideoSoundKey(video.key)] = `<Audio ${++audio}>`
  for (const item of clip.audios) labels[item.key] = `<Audio ${++audio}>`
  return labels
}

/** The summary's bracketed task names for a clip's references, in MiniMax's words, each once (joined " + " in the summary). */
export function h3SummaryTasks(clip: Pick<H3Clip, 'pictures' | 'videos' | 'audios' | 'guides'>): string[] {
  const tasks = [
    clip.pictures.length ? 'reference generation' : '',
    clip.videos.some((video) => video.use === 'edit') ? 'video editing' : '',
    clip.videos.some((video) => video.use === 'continue') ? 'video continuation' : '',
    clip.videos.some((video) => video.use === 'structure' || video.use === 'reference') ? 'reference generation' : '',
    clip.audios.some((audio) => audio.use === 'voice' || audio.use === 'music') || clip.videos.some((video) => video.audio && soundOf(video) === 'reference') ? 'audio reference' : '',
    clip.audios.some((audio) => audio.use === 'copy') || clip.videos.some((video) => video.audio && soundOf(video) === 'copy') ? 'audio reuse' : '',
    clip.guides.length ? 'keyframe completion' : '',
  ]
  return [...new Set(tasks.filter(Boolean))]
}

/** What a reference video's own soundtrack is to the clip: copied (an edit keeps its sound, or the caller says so) or only referenced. */
const soundOf = (video: H3Clip['videos'][number]) => (video.audioRetention ?? (video.use === 'edit' ? 'partially_copy' : 'reference')) === 'reference' || video.audioRetention === 'weak_reference' ? 'reference' : 'copy'

const TAG = /\{\{\s*([^{}]+?)\s*\}\}/g
const CUT_VERB = /^(the camera\s+)?(cuts?|jump cuts?|smash cuts?|match cuts?|hard cuts?|dissolves?|fades?)\b/i

/** A later shot's header and text as MiniMax writes it: `[Shot N] At MM:SS.mmm, the camera cuts to …` (unless the text says how it cuts; a leading article goes lower case after it). */
export const cutLine = (number: number, at: number, body: string) => `[Shot ${number}] At ${timeMark(at)}, ${CUT_VERB.test(body) ? body : `the camera cuts to ${body.replace(/^(?:A|An|The)\b/, (article) => article.toLowerCase())}`}`.trimEnd()

const CAMERA_PLACE = { behind: 'behind', 'in front': 'in front of', 'left side': 'at the left side of', 'right side': 'at the right side of', above: 'above', below: 'below', inside: 'inside' } as const
const CAMERA_PLACE_ALONE = { behind: 'behind', 'in front': 'in front', 'left side': 'at the left side', 'right side': 'at the right side', above: 'above', below: 'below', inside: 'inside' } as const
const CAMERA_HEIGHT = { low: 'a low angle', eye: 'eye level', high: 'a high angle' } as const
const FRAME_SPOT = { left: 'stands on the left of the frame', centre: 'stands in the centre of the frame', right: 'stands on the right of the frame', foreground: 'stands in the foreground', background: 'stands in the background', 'far end': 'stands at the far end of the frame', 'off screen': 'is off screen' } as const
const MOVE_DIRECTION = { 'toward camera': 'toward the camera', 'away from camera': 'away from the camera', 'left to right': 'from left to right', 'right to left': 'from right to left', up: 'up', down: 'down', none: '' } as const
const FACING = { camera: 'facing the camera', 'away from camera': 'facing away from the camera', 'frame left': 'facing frame left', 'frame right': 'facing frame right' } as const

const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)

/**
 * A shot's staging as the sentences H3 reads, camera first (MiniMax's guide writes composition that way): the camera ("The
 * camera is behind Aya at a low angle."), each placement ("Aya stands in the foreground, facing away from the camera.") and the
 * move ("Aya moves away from the camera toward the Gundam."; none for direction `none`). Something worn goes into its wearer's
 * sentence, and someone inside a vehicle is placed in it ("Rei is inside The Gundam, in the centre of the frame, facing the
 * camera."). Names go through `resolve`, so `{{Name}}` tags become the labels the rest of the prompt uses.
 */
export function stagingSentences(staging: H3Staging, resolve: (text: string) => string): string[] {
  const sentences: string[] = []
  const { camera, move } = staging
  // whom the camera is by is a name: a place phrase written into it ("front of The Gundam" for "in front of The Gundam") is taken off
  const by = (camera.of ?? '').trim().replace(/^(?:in\s+)?(?:front|back)\s+of\s+|^(?:behind|above|below|inside|beside)\s+|^(?:at\s+the\s+)?(?:left|right)\s+(?:side\s+)?of\s+|^of\s+/i, '').trim()
  const of = by ? resolve(by) : ''
  sentences.push(of ? `The camera is ${CAMERA_PLACE[camera.place]} ${of} at ${CAMERA_HEIGHT[camera.height]}.` : `The camera is at ${CAMERA_HEIGHT[camera.height]}, ${CAMERA_PLACE_ALONE[camera.place]}.`)
  // something worn stands nowhere of its own: it goes into its wearer's sentence ("Rei, in the Pilot suit, stands…")
  const wornBy = new Map<string, string[]>()
  for (const placement of staging.placements) {
    const wearer = placement.worn?.trim()
    if (wearer) wornBy.set(wearer.toLowerCase(), [...(wornBy.get(wearer.toLowerCase()) ?? []), resolve(placement.name.trim())])
  }
  for (const placement of staging.placements) {
    if (placement.worn?.trim()) continue
    const name = resolve(placement.name.trim())
    if (!name) continue
    const worn = wornBy.get(placement.name.trim().toLowerCase())
    const who = worn?.length ? `${capital(name)}, in ${worn.join(' and ')},` : capital(name)
    // someone inside a vehicle is seen in it ("Rei is inside The Gundam, in the centre of the frame, facing the camera")
    const inside = placement.in?.trim() ? resolve(placement.in.trim()) : ''
    const where = inside ? `is inside ${inside}, ${FRAME_SPOT[placement.spot].replace(/^stands /, '')}` : FRAME_SPOT[placement.spot]
    sentences.push(placement.spot === 'off screen' ? `${who} ${FRAME_SPOT[placement.spot]}.` : `${who} ${where}, ${FACING[placement.facing]}.`)
  }
  const who = resolve(move.who.trim())
  if (who && move.direction !== 'none') {
    const toward = move.toward?.trim() ? ` toward ${resolve(move.toward.trim())}` : ''
    sentences.push(`${capital(who)} moves ${MOVE_DIRECTION[move.direction]}${toward}.`)
  }
  return sentences
}

const RETENTION_REASON: Record<H3Retention, string> = {
  fully_preserved: 'its identity and appearance are retained',
  partially_preserved: 'its main features are kept and details may change',
  attribute_transfer: 'only its look is carried over',
  weak_reference: 'it is followed loosely',
}
const AUDIO_REASON: Record<H3AudioRetention, string> = {
  fully_copy: 'the sound is reproduced as it is',
  partially_copy: 'parts of the sound are kept',
  reference: 'its character guides the new sound',
  weak_reference: 'it is followed loosely',
}
const VIDEO_USE = { edit: 'the source video to edit', continue: 'the clip this one continues', structure: 'a video whose motion and structure the clip follows', reference: 'a reference video' } as const
/** A reference video's role in its retention line (MiniMax's guide: `<Video 1> (cut and pacing structure): ...`). */
const VIDEO_ROLE = { edit: 'edit source', continue: 'continuation source', structure: 'motion and structure', reference: 'reference video' } as const

/** The speaker word of a voiceover by someone in frame: their voice from off screen (their closed lips are said where they are seen). */
export const offscreenSpeaker = (name: string) => `the off-screen voice of ${name}`

/** Names in a list as a sentence says them: "June and Max", "June, Max and Ann". */
const joinNames = (names: readonly string[]) => names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}` : names.join('')

/**
 * A line's words as the audio model says them: an ellipsis is a comma inside the line and a full stop at its end (none before a
 * cutoff), emoji are dropped, and runs of repeated punctuation shrink (`?!?!` is `?!`, `!!!` is `!`).
 */
function cleanedWords(text: string, cutoff: boolean): string {
  return text
    .replace(/\p{Extended_Pictographic}|[\uFE0F\u200D]/gu, '')
    .replace(/\s*(?:…|\.{2,})\s*(?=[?!])/g, '')
    .replace(/\s*(?:…|\.{2,})\s*$/, cutoff ? '' : '.')
    .replace(/\s*(?:…|\.{2,})\s*/g, ', ')
    .replace(/,(\s*,)+/g, ',')
    .replace(/[?!]{2,}/g, (run) => run.includes('?') && run.includes('!') ? '?!' : run[0]!)
    .replace(/\s{2,}/g, ' ')
    .trim()
}

/**
 * One spoken line as MiniMax writes it: `June (S1), a low warm voice, climbs the stair and says: <d>[English] Words.</d>`. `who` is
 * how the text names the speaker ("June", "<Subject 1>"; '' when nameless), `id` the bare id ("S1", written `(S1)`; several ids
 * joined by commas for a joint line), `voice` the voice phrase said this time ('' after the speaker's first line) and `action`
 * what the speaker does while speaking ('' for none). Scratch and Scripts share it, so a line reads the same in both.
 */
export function h3SpokenLine(line: {
  who: string; id: string; voice: string; action: string; words: string; language: string; voiceover: boolean
  /** Said together by several speakers: the verb is plural ("say together") and `id` lists their ids ("S1,S2"). */
  joint?: boolean
  /** The line runs across a cut: `<scenetrans>` is written as plain text at both sides of its `<d>` block. */
  crossesCut?: boolean
  /** The line runs to the end of the clip: `<|cutoff|>` closes it inside the `<d>`, in place of the period. */
  cutoff?: boolean
  /** The on-screen person whose closed lips a voiceover keeps ("June's lips remain completely closed"); absent, "their". */
  visible?: string
}): string {
  // after a name the voice goes on the sentence: "June (S1), a low warm voice," (an acronym keeps its capitals)
  const voice = plainSentence(line.voice).replace(/^[A-Z](?=[a-z\s])/, (c) => line.who ? c.toLowerCase() : c)
  const id = `(${line.id})`
  const label = line.who ? (voice ? `${line.who} ${id}, ${voice},` : `${line.who} ${id}`) : voice ? `${voice} ${id}` : id
  const action = plainSentence(line.action)
  // MiniMax's lines end on their own punctuation inside the tag (a line cut short there mumbles); a line that runs to the end of the clip closes with its cutoff token instead
  const words = cleanedWords(line.words, Boolean(line.cutoff))
  const said = line.cutoff ? `${words}<|cutoff|>` : words.replace(/[\p{L}\p{N}]$/u, (last) => `${last}.`)
  const block = `<d>[${line.language.trim() || 'English'}] ${said}</d>`
  const tagged = line.crossesCut ? `<scenetrans>${block}<scenetrans>` : block
  // an action with an "and" of its own takes a comma before the "and says"
  const doing = action ? `${action}${/\band\b/i.test(action) ? ',' : ''} and ` : ''
  const verb = line.joint ? 'say together' : 'says'
  const voiceover = line.voiceover ? ' in an off-screen voiceover' : ''
  const closed = line.voiceover ? ` while ${line.visible ? `${line.visible}'s` : 'their'} lips remain completely closed.` : ''
  const spoken = `${label} ${doing}${verb}${voiceover}: ${tagged}${closed}`
  // the line is a sentence of its own after the shot's text: a voice written in lower case starts it with a capital
  return spoken.charAt(0).toUpperCase() + spoken.slice(1)
}

/**
 * The names a shot's blocking and staging put in frame, as written: the `{{tags}}` of the blocking sentences that do not say "off
 * screen", and the staging's placements that are neither off screen nor something worn (its wearer is placed). Each name once, in
 * the order it is first named.
 */
function framedNames(words: Pick<H3Words, 'blocking' | 'staging'>): string[] {
  const names: string[] = []
  const add = (raw: string) => {
    const name = raw.replace(/[{}]/g, '').trim()
    if (name && !names.some((item) => item.toLowerCase() === name.toLowerCase())) names.push(name)
  }
  for (const sentence of words.blocking?.sentences ?? []) {
    if (/\boff screen\b/i.test(sentence)) continue
    for (const match of sentence.matchAll(TAG)) add(match[1]!)
  }
  for (const placement of words.staging?.placements ?? []) {
    if (placement.spot === 'off screen' || placement.worn?.trim()) continue
    add(placement.name)
  }
  return names
}

/**
 * The prompt `clip` sends for `words`: `words.raw` as it is, else the format of the clip's task. `pinned` names the reference
 * pictures the compiler wired as the exact first and last frames: the references task's retention lines name them.
 */
export function renderH3Prompt(clip: H3Clip, words: H3Words, pinned?: H3PinnedPictures): string {
  if (words.raw !== null && words.raw.trim() !== '') return words.raw
  const references = clip.task === 'references'
  const labels = h3ReferenceLabels(clip)
  const lastShot = Math.max(1, words.shots.length)
  const silentClip = (words as { silent?: boolean }).silent === true
  // the exact first and last frames, when the compiler wired them as reference pictures too (slots after the clip's pictures); a number outside them names nothing and is not written
  const pictureNumber = (number: number | null | undefined) => typeof number === 'number' && Number.isInteger(number) && number >= 1 && number <= clip.pictures.length + 2 ? number : null
  const opening = references ? pictureNumber(pinned?.first) : null
  const closing = references ? pictureNumber(pinned?.last) : null
  const stopped = (text: string) => text && !/[.!?>]$/.test(text) ? `${text}.` : text

  // `{{Name}}` names a reference picture: its <Subject N> on the references task, else its name (with its notes on first mention)
  const described = new Set<string>()
  const resolve = (text: string) => text.replace(TAG, (_whole, raw: string) => {
    const name = raw.trim()
    const index = clip.pictures.findIndex((picture) => picture.name.trim().toLowerCase() === name.toLowerCase())
    if (index < 0) return name
    if (references) return `<Subject ${index + 1}>`
    const picture = clip.pictures[index]!
    const first = !described.has(picture.key)
    described.add(picture.key)
    return first && picture.notes.trim() ? `${picture.name.trim()} (${plainSentence(picture.notes)})` : picture.name.trim()
  })

  const speakerOf = (id: string) => words.speakers.find((item) => item.id === id)
  const nameOf = (id: string) => speakerOf(id)?.name?.trim() ?? ''
  const voiceOf = (id: string) => plainSentence(speakerOf(id)?.voice ?? '')

  // who a speaker is called in the text: on the references task the subject a voice clip is bound to, else the voice described on first mention
  const subjectOf = (speaker: string, voice: string) => {
    const clipOfVoice = clip.audios.find((audio) => audio.use === 'voice' && audio.speaker === speaker)
    if (clipOfVoice) {
      const haystack = `${voice} ${clipOfVoice.notes}`.toLowerCase()
      const index = clip.pictures.findIndex((picture) => picture.name.trim() && haystack.includes(picture.name.trim().toLowerCase()))
      if (index >= 0) return `<Subject ${index + 1}>`
    }
    // a speaker whose name is a reference picture's is that subject
    const name = nameOf(speaker).toLowerCase()
    const index = name ? clip.pictures.findIndex((picture) => picture.name.trim().toLowerCase() === name) : -1
    return index < 0 ? null : `<Subject ${index + 1}>`
  }

  // where everyone is when shot 1 opens: the blocking track's sentences when it has any, else the staging's (resolved in reading order)
  const blocking = (words.blocking?.sentences ?? []).map((sentence) => sentence.trim()).filter(Boolean)
  const placement = (): string[] => blocking.length ? blocking.map((sentence) => resolve(sentence)) : words.staging ? stagingSentences(words.staging, resolve) : []

  // who is in frame in shot 1, and who speaks anywhere in the clip: a person in frame who never does "stays silent" (only the
  // people `words.people` names, when it names them)
  const framed = framedNames(words)
  const inFrame = new Set(framed.map((name) => name.toLowerCase()))
  const speaking = new Set(words.lines.filter((line) => line.words.trim()).flatMap((line) => [line.speaker, ...(line.with ?? [])]).map((id) => nameOf(id).toLowerCase()).filter(Boolean))
  const people = words.people ? new Set(words.people.map((name) => name.trim().toLowerCase())) : null
  const silent = (): string[] => framed
    .filter((name) => (!people || people.has(name.toLowerCase())) && !speaking.has(name.toLowerCase()))
    .map((name) => `${capital(resolve(`{{${name}}}`))} stays silent.`)

  const linesOf = (shot: number) => words.lines.filter((line) => Math.min(Math.max(line.shot, 1), Math.max(1, words.shots.length)) === shot && line.words.trim())

  // several speakers say a line together: their names when all have one ("June and Max (S1,S2) say together"), else their ids
  const introduced = new Set<string>()
  const jointLine = (line: H3Line, ids: string[]) => {
    const names = ids.map((id) => nameOf(id))
    return h3SpokenLine({ who: names.every(Boolean) ? joinNames(names) : '', id: ids.join(','), voice: '', action: resolve(line.action ?? ''), words: line.words, language: line.language, voiceover: line.voiceover, joint: true, crossesCut: line.crossesCut, cutoff: line.cutoff })
  }
  const spoken = (line: H3Line) => {
    const others = [...new Set((line.with ?? []).map((id) => id.trim()).filter((id) => id !== '' && id !== line.speaker))]
    if (others.length) return jointLine(line, [line.speaker, ...others])
    const first = !introduced.has(line.speaker)
    introduced.add(line.speaker)
    const name = nameOf(line.speaker)
    const voice = voiceOf(line.speaker)
    // a named speaker goes by the name every time, the voice said once after it: "June (S1), a low warm voice, says"; a speaker
    // with no name is the voice on first mention ("A low warm voice (S1) says"), then the id alone
    // (a speaker with a reference picture is written as its subject, `<Subject 1> (S1)`, on every line)
    const subject = references ? subjectOf(line.speaker, voice) : null
    // a voiceover by someone in frame is their voice from off screen, and their lips stay closed where they are seen
    const seen = subject ?? name
    const offscreen = line.voiceover && name !== '' && inFrame.has(name.toLowerCase())
    const voiced = clip.audios.some((audio) => audio.use === 'voice' && audio.speaker === line.speaker)
    return h3SpokenLine({
      who: offscreen && !subject ? offscreenSpeaker(seen) : seen,
      id: line.speaker,
      voice: !first || (subject && voiced) ? '' : voice,
      action: resolve(line.action ?? ''),
      words: line.words,
      language: line.language,
      voiceover: line.voiceover,
      crossesCut: line.crossesCut,
      cutoff: line.cutoff,
      visible: offscreen ? seen : undefined,
    })
  }

  // one shot's text and its dialogue lines; a later shot is headed by its cut time
  const shotBody = (index: number) => {
    const raw = words.shots[index]?.text.trim() ?? ''
    const lines = linesOf(index + 1)
    // shot 1 also says who in frame stays silent: after its own words, before its lines
    const quiet = index === 0 ? silent() : []
    if (lines.some((line) => line.after !== undefined)) {
      // lines placed inside the shot, in playback order: each after as many of its sentences as `after` says, the others after
      // them all (the silent notices after the shot's own words); resolved in reading order, so a name's notes and a voice come with their first mention
      const sentences = shotSentences(raw)
      const place = (line: H3Line) => line.after === undefined ? sentences.length : Math.min(Math.max(0, Math.floor(line.after)), sentences.length)
      const parts: { text: string; said: boolean }[] = []
      for (let count = 0; count <= sentences.length; count++) {
        if (count > 0) parts.push({ text: resolve(sentences[count - 1]!), said: false })
        if (count === sentences.length) for (const sentence of quiet) parts.push({ text: sentence, said: false })
        for (const line of lines) if (place(line) === count) parts.push({ text: spoken(line), said: true })
      }
      // a sentence that a line follows ends on its stop
      return parts.map((part, at) => !part.said && at < parts.length - 1 && !/[.!?]$/.test(part.text) ? `${part.text}.` : part.text).join(' ')
    }
    const text = resolve(raw)
    const said = lines.map(spoken)
    const stopped = (quiet.length || said.length) && text && !/[.!?]$/.test(text) ? `${text}.` : text
    return [stopped, ...quiet, ...said].filter(Boolean).join(' ')
  }
  const shotLine = (index: number, lead: string) => {
    if (index === 0) {
      // where everyone is comes before the shot's own words (resolved first, so a name's notes come with its first mention there)
      const staged = placement().join(' ')
      const begins = opening !== null ? `The shot begins from <Picture ${opening}>.` : ''
      const body = [lead, begins, staged, shotBody(0)].filter(Boolean).join(' ')
      return `[Shot 1] ${closing !== null && lastShot === 1 ? `${stopped(body)} The shot ends on <Picture ${closing}>.` : body}`.trimEnd()
    }
    const body = shotBody(index)
    return cutLine(index + 1, words.shots[index]!.at, closing !== null && index + 1 === lastShot ? `${stopped(body)} The shot ends on <Picture ${closing}>.` : body)
  }
  const shotLines = (lead: string) => Array.from({ length: Math.max(1, words.shots.length) }, (_, index) => shotLine(index, index === 0 ? lead : ''))

  const style = plainSentence(resolve(words.style))
  const lead = style ? `${style}.` : ''
  // MiniMax's style embeddings (`embedding:<name>`) are the last line of the whole prompt, where its guide puts them
  const embeddings = words.embeddings.map((name) => name.trim()).filter(Boolean).map((name) => name.startsWith('embedding:') ? name : `embedding:${name}`).join(' ')

  if (!references) {
    const alignment = alignmentLine({ first: Boolean(clip.first), last: Boolean(clip.last) }, h3SecondsOf(h3Frames(clip.seconds)), lastShot)
    // resolved in reading order, so a name's notes come with its first mention
    const description = shotLines(lead).join(' ')
    const body = baseSections({ description, sound: resolve(words.soundscape.trim()), music: resolve(words.music.trim()), silent: silentClip })
    return [alignment ? `${alignment}\n\n${body}` : body, embeddings].filter(Boolean).join('\n')
  }

  const definitions: string[] = []
  for (const [index, picture] of clip.pictures.entries()) {
    definitions.push(`<Subject ${index + 1}> is ${picture.name.trim() || 'a subject'} in ${labels[picture.key]}${picture.notes.trim() ? `, ${plainSentence(picture.notes)}` : ''}.`)
  }
  if (opening !== null) definitions.push(`<Picture ${opening}> is the first frame of [Shot 1], the exact picture the shot opens on.`)
  if (closing !== null) definitions.push(`<Picture ${closing}> is the last frame of [Shot ${lastShot}], the exact picture the shot ends on.`)
  for (const video of clip.videos) {
    definitions.push(`${labels[video.key]} is ${VIDEO_USE[video.use]}${video.notes.trim() ? `: ${plainSentence(video.notes)}` : ''}.`)
    if (video.audio) definitions.push(`${labels[h3VideoSoundKey(video.key)]} is the soundtrack of ${labels[video.key]}.`)
  }
  for (const audio of clip.audios) {
    if (audio.use === 'voice') {
      // a voice reference speaks for the picture subject its speaker is, else for the speaker's id (MiniMax's binding wording)
      const bound = audio.speaker ? subjectOf(audio.speaker, voiceOf(audio.speaker)) : null
      const id = audio.speaker?.trim() ?? ''
      definitions.push(`${labels[audio.key]} is the voice-timbre reference for ${bound ? `${bound} (${id})` : id ? `speaker ${id}` : 'a speaker'}.`)
      continue
    }
    const what = audio.use === 'music' ? 'music to follow' : 'a sound to copy'
    definitions.push(`${labels[audio.key]} is ${what}${audio.notes.trim() ? `: ${plainSentence(audio.notes)}` : ''}.`)
  }

  // MiniMax's retention lines: a subject says where it appears, a video its role, an audio track nothing more than its marker
  const retention: string[] = []
  const appears = Array.from({ length: Math.max(1, words.shots.length) }, (_, index) => `[Shot ${index + 1}]`).join(', ')
  const line = (label: string, marker: string, notes: string, fallback: string) => `${label}: ${marker} - ${plainSentence(notes) || fallback}.`
  for (const [index, picture] of clip.pictures.entries()) retention.push(line(`<Subject ${index + 1}> (appears in ${appears})`, picture.retention, picture.notes, RETENTION_REASON[picture.retention]))
  if (opening !== null) retention.push(line(`<Picture ${opening}> ([Shot 1] first frame)`, 'fully_preserved', '', 'the exact opening frame'))
  if (closing !== null) retention.push(line(`<Picture ${closing}> ([Shot ${lastShot}] last frame)`, 'fully_preserved', '', 'the exact closing frame'))
  for (const video of clip.videos) retention.push(line(`${labels[video.key]} (${VIDEO_ROLE[video.use]})`, video.retention, video.notes, RETENTION_REASON[video.retention]))
  for (const video of clip.videos) if (video.audio) {
    const marker = video.audioRetention ?? (video.use === 'edit' ? 'partially_copy' : 'reference')
    retention.push(line(labels[h3VideoSoundKey(video.key)]!, marker, '', marker === 'reference' ? `the voices and sounds of ${labels[video.key]} carry on without being copied` : AUDIO_REASON[marker]))
  }
  // a music reference reads "reference - music to follow" (plan §2.4); its notes go in its definition
  for (const audio of clip.audios) retention.push(audio.use === 'music' ? line(labels[audio.key]!, audio.retention, '', 'music to follow') : line(labels[audio.key]!, audio.retention, audio.notes, AUDIO_REASON[audio.retention]))

  const editing = clip.videos.findIndex((video) => video.use === 'edit')
  const said = plainSentence(resolve(words.summary)) || plainSentence(resolve(words.shots[0]?.text ?? ''))
  // the summary gets where everyone is (the blocking's sentences without any camera move, else the staging's without its move)
  const staged = blocking.length
    ? blocking.filter((sentence) => !isCameraMoveSentence(sentence)).map((sentence) => resolve(sentence)).join(' ')
    : words.staging ? stagingSentences({ ...words.staging, move: { ...words.staging.move, direction: 'none' } }, resolve).join(' ') : ''
  const summary = `[${h3SummaryTasks(clip).join(' + ')}] ${[editing >= 0 ? `The target video is an edited version of <Video ${editing + 1}>.` : '', staged, said ? `${said}.` : ''].filter(Boolean).join(' ')}`.trimEnd()

  const detailed = [lead, ...shotLines('')].filter(Boolean).join('\n')
  return [
    namedSections([
      ['subject_definitions', definitions.join('\n')],
      ['summary', summary],
      ['retention_analysis', retention.join('\n')],
      ['detailed_description', detailed],
      ['overall_soundscape', resolve(words.soundscape.trim()) || (silentClip ? 'N/A' : QUIET_SOUNDSCAPE)],
      ['non_diegetic_music', resolve(words.music.trim()) || 'N/A'],
    ]),
    embeddings,
  ].filter(Boolean).join('\n')
}

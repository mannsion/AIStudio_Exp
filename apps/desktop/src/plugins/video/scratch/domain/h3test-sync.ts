import { h3ReferenceLabels, h3SummaryTasks, h3VideoSoundKey } from '~/lib/video/h3-prompt'
import type { MediaItem, ScratchParts } from '../contracts/types'

/** H3's prompt sections, in the order MiniMax writes them. */
export const H3_SECTIONS = ['subject_definitions', 'summary', 'retention_analysis', 'detailed_description', 'overall_soundscape', 'non_diegetic_music'] as const
export type H3Section = (typeof H3_SECTIONS)[number]
/** A section's heading at the start of a line ("summary:"), with its name. */
export const SECTION_HEAD = new RegExp(`^(${H3_SECTIONS.join('|')}):[ \\t]*`, 'gm')

/** A hand-written H3 prompt's sections by name, each one's text after its "name:". */
export function promptSections(prompt: string): Map<H3Section, string> {
  const marks = [...prompt.matchAll(SECTION_HEAD)]
  const sections = new Map<H3Section, string>()
  marks.forEach((mark, index) => sections.set(mark[1] as H3Section, prompt.slice(mark.index! + mark[0].length, marks[index + 1]?.index ?? prompt.length).trim()))
  return sections
}
/** The sections written back in MiniMax's order, a blank line between them. */
export const joinSections = (sections: Map<H3Section, string>): string => H3_SECTIONS.filter((name) => sections.has(name)).map((name) => `${name}:\n${sections.get(name)}`).join('\n\n')

/** A prompt that is all sections, each once: the only kind a sync may rewrite without losing anything. */
export function wholeSections(prompt: string): boolean {
  const first = /^(?:subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music):/m.exec(prompt)
  if (!first || prompt.slice(0, first.index).trim()) return false
  const heads = [...prompt.matchAll(SECTION_HEAD)].map((match) => match[1])
  return new Set(heads).size === heads.length
}

/** The reference picture that carries video 1's look into a video that follows it (a closed-mouth still of video 1's active take). */
export const LOOK_NAME = 'Look of video 1'

/** The style a prompt's video has: detailed_description before [Shot 1]. */
export const styleOf = (prompt: string): string => (promptSections(prompt).get('detailed_description') ?? '').split(/\[Shot 1\]/)[0]!.trim()

const AUDIO_MARKERS = ['fully_copy', 'partially_copy', 'reference', 'weak_reference']
const VIDEO_USE: Record<string, string> = { edit: 'the source video to edit', continue: 'the clip this one continues', structure: 'a video whose motion and structure the clip follows', reference: 'a reference video' }
const VIDEO_ROLE: Record<string, string> = { edit: 'edit source', continue: 'continuation source', structure: 'motion and structure', reference: 'reference video' }
const sentence = (text: string) => { const plain = text.trim().replace(/[.\s]+$/, ''); return plain ? plain.charAt(0).toLowerCase() + plain.slice(1) : '' }

/** A section's lines by the reference each one opens with (`<Subject 1> …`), and its other lines. */
function linesOf(text: string): { byLabel: Map<string, string>; other: string[] } {
  const byLabel = new Map<string, string>()
  const other: string[] = []
  for (const line of text.split('\n').map((one) => one.trim()).filter(Boolean)) {
    const label = /^(<(?:Subject|Picture|Video|Audio) \d+>)/.exec(line)?.[1]
    if (!label) other.push(line)
    else if (!byLabel.has(label)) byLabel.set(label, line)
  }
  return { byLabel, other }
}

/** Video 1 for a video that follows it: its prompt and the reference pictures it has (a subject line is copied only for the same picture). */
export type PromptLead = { prompt: string; pictures: readonly string[] }

/**
 * A video's raw prompt brought in line with the inputs its render sends (`parts`): every input it sends is defined and kept in
 * MiniMax's own words, nothing it does not send is named, the summary opens with the inputs' own task, an audio clip's retention
 * is an audio one. A video that follows video 1 (`lead`) takes video 1's style and subject lines word for word. The user's and
 * Bit's own words stay as they are; a prompt that is not all sections is left as written.
 */
export function syncedPrompt(raw: string, parts: ScratchParts, media: readonly MediaItem[], lead: PromptLead | null = null): string {
  if (!raw.trim() || !wholeSections(raw)) return raw
  const sections = promptSections(raw)
  const labels = h3ReferenceLabels(parts)
  const defs = linesOf(sections.get('subject_definitions') ?? '')
  const keeps = linesOf(sections.get('retention_analysis') ?? '')
  const leadSections = lead && wholeSections(lead.prompt) ? promptSections(lead.prompt) : null
  const leadDefs = leadSections ? linesOf(leadSections.get('subject_definitions') ?? '') : null
  const leadKeeps = leadSections ? linesOf(leadSections.get('retention_analysis') ?? '') : null
  const isLook = (key: string) => media.find((item) => item.id === key)?.origin.by === 'clip'
  const defined: string[] = []
  const kept: string[] = []

  parts.pictures.forEach((picture, index) => {
    const subject = `<Subject ${index + 1}>`
    const label = labels[picture.key]!
    // video 1's look: its colour, light, skin and art style only, never its pose, framing or expression
    if (picture.name === LOOK_NAME) {
      defined.push(`${subject} is the look of the video in ${label}: its colour grade, lighting, skin and art style.`)
      kept.push(`${subject} (appears in [Shot 1]): attribute_transfer - colour grade, lighting, skin and art style only, not its pose, framing or expression.`)
      return
    }
    // a follower's subject is video 1's, word for word, while it is the same picture
    const same = lead?.pictures[index] === picture.key
    const leadDef = same ? leadDefs?.byLabel.get(subject) : undefined
    const def = leadDef ?? defs.byLabel.get(subject)
    defined.push(def && def.includes(label) ? def : `${subject} is ${picture.name.trim() || 'the subject'}${picture.notes.trim() ? `, ${sentence(picture.notes)}` : ''} in ${label}.`)
    kept.push((same ? leadKeeps?.byLabel.get(subject) : undefined) ?? keeps.byLabel.get(subject) ?? `${subject} (appears in [Shot 1]): ${picture.retention} - the face, skin tone, hair and outfit.`)
  })
  parts.videos.forEach((video) => {
    const label = labels[video.key]!
    if (isLook(video.key)) {
      defined.push(`${label} is a reference video: match its colour grade, lighting and look.`)
      kept.push(`${label} (reference video): reference - colour grade and lighting.`)
      return
    }
    defined.push(defs.byLabel.get(label) ?? `${label} is ${VIDEO_USE[video.use] ?? 'a reference video'}${video.notes.trim() ? `: ${sentence(video.notes)}` : ''}.`)
    kept.push(keeps.byLabel.get(label) ?? `${label} (${VIDEO_ROLE[video.use] ?? 'reference video'}): ${video.retention} - ${video.notes.trim() ? sentence(video.notes) : 'as it is'}.`)
  })
  parts.videos.forEach((video) => {
    if (!video.audio) return
    const label = labels[h3VideoSoundKey(video.key)]
    if (!label) return
    defined.push(`${label} is the soundtrack of ${labels[video.key]}.`)
    kept.push(`${label}: reference - the voices and sounds of ${labels[video.key]} carry on without being copied.`)
  })
  parts.audios.forEach((audio) => {
    const label = labels[audio.key]!
    const speaker = audio.speaker || 'S1'
    const marker = AUDIO_MARKERS.includes(audio.retention) ? audio.retention : 'reference'
    const binding = parts.pictures.length === 1 ? `<Subject 1> (${speaker})` : `speaker ${speaker}`
    const fresh = audio.use === 'voice' ? `${label} is the voice-timbre reference for ${binding}.` : audio.use === 'music' ? `${label} is music to follow.` : `${label} is a sound to reuse as it is.`
    const def = defs.byLabel.get(label)
    defined.push(def && (audio.use !== 'voice' || /voice/i.test(def)) ? def : fresh)
    // an audio clip's retention is an audio one (a picture's fully_preserved is not)
    const keep = keeps.byLabel.get(label)
    const keepMarker = keep ? /^<Audio \d+>[^:\n]*:\s*([a-z_]+)/.exec(keep)?.[1] : undefined
    kept.push(keep && keepMarker && AUDIO_MARKERS.includes(keepMarker) ? keep
      : keep && keepMarker ? keep.replace(new RegExp(`:\\s*${keepMarker}\\b`), `: ${marker}`)
      : `${label}: ${marker} - ${audio.use === 'voice' ? 'the voice timbre' : audio.use === 'music' ? 'music to follow' : 'the sound as it is'}.`)
  })

  sections.set('subject_definitions', [...defined, ...defs.other].join('\n'))
  sections.set('retention_analysis', [...kept, ...keeps.other].join('\n'))
  // the summary opens with the inputs' own task
  const tasks = h3SummaryTasks(parts)
  const summary = sections.get('summary') ?? ''
  if (tasks.length) sections.set('summary', `[${tasks.join(' + ')}] ${summary.replace(/^\s*\[[^\]]*\]\s*/, '')}`.trim())
  // a follower's style is video 1's, word for word
  const leadStyle = leadSections ? styleOf(lead!.prompt) : ''
  const detail = sections.get('detailed_description') ?? ''
  if (leadStyle && detail.includes('[Shot 1]')) sections.set('detailed_description', `${leadStyle}\n\n[Shot 1]${detail.split(/\[Shot 1\]/).slice(1).join('[Shot 1]')}`)
  return joinSections(sections)
}

/** A word for a local detail that H3 spreads over everything a shot shows (fluids, wetness, tears). */
export const SPREADING = /\b(fluids?|juices?|wet\w*|tears?|tear-streaked|teary|crying|cries|sobs?|sweat\w*|drip\w*|soak\w*|leak\w*|trickl\w*|seep\w*|ooz\w*|spit\w*|drool\w*|saliva)\b/i
/** A shot whose opening frames it as a close-up. */
export const isCloseUp = (shot: string) => /\b(extreme close-up|close-up|close up|macro)\b/i.test(shot.slice(0, 160))

/**
 * When the video comes back to a wider shot after a close-up that holds a spreading detail (a trickle, tears): the seconds of
 * each such cut, read from "[Shot N] At MM:SS.mmm". H3 reads every word on every frame (its attention has no mask and the shot
 * times are only words), so the detail bleeds into the shots around it; a clean frame pinned there (a guide keyframe, the one
 * time-local conditioning H3 has) brings her back as the picture shows her.
 */
export function returnCuts(raw: string): number[] {
  const detail = promptSections(raw).get('detailed_description') ?? ''
  const shots = detail.split(/(?=\[Shot \d+\])/).filter((one) => /^\[Shot \d+\]/.test(one))
  const cuts: number[] = []
  let afterDetail = false
  for (const shot of shots) {
    const at = /^\[Shot \d+\]\s*At (\d{2}):(\d{2})\.(\d{3})/.exec(shot)
    const seconds = at ? Number(at[1]) * 60 + Number(at[2]) + Number(at[3]) / 1000 : 0
    const close = isCloseUp(shot)
    if (afterDetail && !close && seconds > 0) cuts.push(seconds)
    if (close && SPREADING.test(shot.replace(/<d>[\s\S]*?<\/d>/g, ' '))) afterDetail = true
    else if (!close) afterDetail = false
  }
  return cuts
}

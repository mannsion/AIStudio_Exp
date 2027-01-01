import { h3Frames, h3SecondsOf } from '~/lib/video/h3'
import { renderH3Prompt } from '~/lib/video/h3-prompt'
import type { H3Clip, H3Guide, H3PinnedPictures } from '~/lib/video/types'
import { pinFrame, secondsOfFrames } from './grid'
import type { H3Spec } from './types'

export type { H3PinnedPictures } from '~/lib/video/types'

/**
 * The exact prompt a spec sends, through the shared writer (`renderH3Prompt`, MiniMax's own formats) the other H3 features use, so
 * the same words read the same everywhere. A spec is mapped onto the `H3Clip` the writer takes; `words.raw` is the user's own
 * prompt and wins.
 */

/**
 * The names of media keys in the session (a pool item's `{{name}}`), by key or by lookup. A reference picture whose own name is
 * blank takes the pool name, so the prompt's `{{tags}}` and its `<Subject N>` lines name what the user sees.
 */
export type H3Names = Record<string, string> | ((key: string) => string | null | undefined)

function nameOf(names: H3Names | undefined, key: string): string {
  const value = typeof names === 'function' ? names(key) : names?.[key]
  return typeof value === 'string' ? value.trim() : ''
}

/**
 * The clip the shared writer sees: the shot's length in seconds, its first and last frames (Frames only: on References they are
 * guides, like the pictures pinned along the shot), the pins' times, the continuation, the first audio pin, the references (a
 * tail's frames as the video's `last`) and the control.
 */
export function specClip(spec: Omit<H3Spec, 'sampling' | 'seed'>, names?: H3Names): H3Clip {
  const references = spec.task === 'references'
  const guides: H3Guide[] = []
  if (references && spec.first) guides.push({ key: spec.first, at: 0 })
  if (references && spec.last) guides.push({ key: spec.last, at: secondsOfFrames(pinFrame(-1, spec.frames)) })
  for (const pin of spec.pins) guides.push({ key: pin.key, at: secondsOfFrames(pinFrame(pin.frame, spec.frames)) })
  const pinned = spec.audioPins[0]
  return {
    task: spec.task,
    seconds: secondsOfFrames(spec.frames),
    width: spec.width,
    height: spec.height,
    first: references ? null : spec.first,
    last: references ? null : spec.last,
    guides,
    continueFrom: spec.continueFrom ? { key: spec.continueFrom.key, audio: spec.continueFrom.sound } : null,
    audioAt: pinned ? { key: pinned.key, at: secondsOfFrames(pinned.frame) } : null,
    pictures: spec.pictures.map((picture) => ({ ...picture, name: picture.name.trim() || nameOf(names, picture.key) })),
    videos: spec.videos.map(({ key, use, audio, notes, retention, audioRetention, last, tail }) => ({ key, use, audio, notes, retention, audioRetention, last: tail?.frames ?? last ?? null })),
    audios: spec.audios,
    control: spec.control,
  }
}

/**
 * The shared writer states the alignment line's end mark from a length kept within 4–15 s (the clips of Scratch); a
 * shot outside that gets its own length there.
 */
function withRealEnd(prompt: string, clip: H3Clip): string {
  if (clip.task !== 'frames' || !clip.last) return prompt
  const written = h3SecondsOf(h3Frames(clip.seconds)).toFixed(2)
  const real = clip.seconds.toFixed(2)
  if (written === real) return prompt
  return prompt.replace(/\d+\.\d{2}(?=-second mark of the target video\.\n)/, real)
}

/**
 * The exact prompt H3 gets for a spec: the words in MiniMax's base or reference format, or `words.raw` as it is. `pinned` names the
 * reference pictures the compiler wired as the exact first and last frames (the references task's retention lines).
 */
export function specPrompt(spec: Omit<H3Spec, 'sampling' | 'seed'>, names?: H3Names, pinned?: H3PinnedPictures): string {
  const clip = specClip(spec, names)
  const prompt = renderH3Prompt(clip, spec.words, pinned)
  if (spec.words.raw !== null && spec.words.raw.trim() !== '') return prompt
  return withRealEnd(prompt, clip)
}

import { H3_CONTINUE_FRAMES, H3_REFERENCE_FRAMES } from '~/lib/video/h3'
import { splitPins, wiredFrames } from './capability'
import { audioRows, audioRowsOfSeconds, latentFrames, secondsOfFrames, tailOnGrid, tokensPerLatentFrame } from './grid'
import { specPrompt } from './prompt'
import type { H3MediaFacts, H3MediaLookup, H3Spec, H3SpecVideo, H3TokenCount } from './types'

/**
 * What a spec costs the DiT, in tokens. H3 packs `[text | keyframe and reference rows | audio | video]` into one
 * sequence with full joint attention, so the work per step grows with the sequence length S: linearly in the layers and with its
 * square in attention. Counted by part, so the page can name the costliest input ("reference video 1: 37k tokens · halve its size").
 * An estimate from the node and model sources, not a measurement of ComfyUI's own count.
 */

/** "37,296": a count with thousands separators. */
export const thousands = (value: number) => Math.round(value).toLocaleString('en-US')

const wordCount = (text: string) => (text.trim() ? text.trim().split(/\s+/).length : 0)

/** The text encoder's rows for a prompt: about 1.35 a word, plus about 120 for the template around it (a usual prompt is 400–700). */
export const textTokens = (prompt: string) => Math.round(wordCount(prompt) * 1.35) + 120

/**
 * A reference picture's rows: scaled to the canvas area (`match`), or kept at its own size up to a 2048 pixel short edge, never
 * enlarged (`max`). A picture whose size is not known counts as the canvas.
 */
export function pictureTokens(canvas: Pick<H3Spec, 'width' | 'height'>, detail: 'match' | 'max', facts: H3MediaFacts | null): number {
  if (detail === 'match' || !facts?.width || !facts.height) return tokensPerLatentFrame(canvas.width, canvas.height)
  const scale = Math.min(1, 2048 / Math.min(facts.width, facts.height))
  return tokensPerLatentFrame(facts.width * scale, facts.height * scale)
}

/**
 * A reference video's rows: the frames it sends (its tail, else its whole length, on the 17k+5 grid) at the canvas size, or its
 * own when that is smaller (the model keeps a smaller clip's size), after the tail's scale. A video of unknown length counts as
 * the usual continuation reference (124 frames).
 */
export function videoTokens(canvas: Pick<H3Spec, 'width' | 'height'>, video: H3SpecVideo, facts: H3MediaFacts | null): { frames: number; tokens: number } {
  const wanted = video.tail?.frames ?? video.last ?? null
  const have = facts?.frames ?? null
  const sent = tailOnGrid(wanted !== null ? (have !== null ? Math.min(wanted, have) : wanted) : (have ?? H3_REFERENCE_FRAMES))
  const scale = video.tail && video.tail.scale > 0 && Number.isFinite(video.tail.scale) ? video.tail.scale : 1
  const width = (facts?.width ?? canvas.width) * scale
  const height = (facts?.height ?? canvas.height) * scale
  const smaller = width * height < canvas.width * canvas.height
  return { frames: sent, tokens: latentFrames(sent) * (smaller ? tokensPerLatentFrame(width, height) : tokensPerLatentFrame(canvas.width, canvas.height)) }
}

const pinLabel = (frame: number) => (frame === -1 ? 'last' : String(frame))

/** DiT tokens of a spec by part: the words, the keyframe rows, the reference rows, the audio rows and the video itself. */
export function specTokens(spec: H3Spec, media: H3MediaLookup): H3TokenCount {
  const canvas = tokensPerLatentFrame(spec.width, spec.height)
  const references = spec.task === 'references'
  const sum = { text: 0, keyframes: 0, references: 0, audio: 0, video: 0 }
  const parts: { label: string; tokens: number }[] = []
  const add = (bucket: keyof typeof sum, label: string, tokens: number) => {
    sum[bucket] += tokens
    parts.push({ label, tokens })
  }

  // the exact frames of a References shot are named in the prompt as reference pictures (`wiredFrames`): the text counts them as such
  const wired = wiredFrames(spec)
  add('text', 'text', textTokens(specPrompt(spec, undefined, wired)))

  // exact frames and pins: a picture is one latent frame at the canvas, a clip or a continuation its latent frames
  if (spec.first) add('keyframes', 'first frame', canvas)
  if (spec.last) add('keyframes', 'last frame', canvas)
  const pins = splitPins(spec.pins, media)
  for (const pin of pins.pictures) add('keyframes', `pin @ ${pinLabel(pin.frame)}`, canvas)
  for (const pin of pins.clips) {
    const facts = media(pin.key)
    // a pinned clip goes in cut to the grid, within what is left of the shot
    const frames = tailOnGrid(Math.min(facts?.frames ?? H3_CONTINUE_FRAMES, Math.max(1, spec.frames - pin.frame)))
    add('keyframes', `clip pin @ ${pin.frame}`, latentFrames(frames) * canvas)
    if (pin.sound && facts?.hasAudio !== false) add('audio', `clip pin @ ${pin.frame} sound`, audioRows(frames))
  }
  if (spec.continueFrom) {
    const facts = media(spec.continueFrom.key)
    const frames = tailOnGrid(Math.min(spec.continueFrom.frames, facts?.frames ?? spec.continueFrom.frames))
    add('keyframes', 'continuation', latentFrames(frames) * canvas)
    if (spec.continueFrom.sound && facts?.hasAudio !== false) add('audio', 'continuation sound', audioRows(frames))
  }

  // the reference model's inputs
  if (references) {
    for (const [index, picture] of spec.pictures.entries()) add('references', `reference picture ${index + 1}`, pictureTokens(spec, spec.sampling.refDetail, media(picture.key)))
    // the exact first and last frames are wired as reference pictures too: one reference picture each, where their slot is
    if (spec.first && wired.first !== null) add('references', `first frame as reference picture ${wired.first}`, pictureTokens(spec, spec.sampling.refDetail, media(spec.first)))
    if (spec.last && wired.last !== null) add('references', `last frame as reference picture ${wired.last}`, pictureTokens(spec, spec.sampling.refDetail, media(spec.last)))
    for (const [index, video] of spec.videos.entries()) {
      const facts = media(video.key)
      const used = videoTokens(spec, video, facts)
      add('references', `reference video ${index + 1}`, used.tokens)
      if (video.audio && facts?.hasAudio !== false) add('audio', `reference video ${index + 1} sound`, audioRows(used.frames))
    }
    for (const [index, audio] of spec.audios.entries()) add('audio', `reference audio ${index + 1}`, audioRowsOfSeconds(media(audio.key)?.seconds ?? 5))
  }

  // audio placed at a frame is cropped to what is left of the shot
  for (const pin of spec.audioPins) {
    const left = Math.max(0, secondsOfFrames(spec.frames - pin.frame))
    const seconds = media(pin.key)?.seconds
    add('audio', `audio pin @ ${pin.frame}`, audioRowsOfSeconds(seconds === undefined ? left : Math.min(seconds, left)))
  }

  // what the shot itself makes
  add('audio', 'audio', audioRows(spec.frames))
  add('video', 'video', latentFrames(spec.frames) * canvas)

  return { ...sum, total: sum.text + sum.keyframes + sum.references + sum.audio + sum.video, parts }
}

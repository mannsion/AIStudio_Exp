/**
 * The one place the app speaks System One (TypeSafe's Jev and servers speaking its shape): `POST systemone` through the shared
 * judge transport. Its question and answer types are the app's judge vocabulary, which other wire shapes translate to and from.
 *
 * Pictures follow docs.typesafe.ai/images (read 2026-10-29): each goes as its own file part of a `multipart/form-data` body whose
 * first part, `request`, is the JSON; `assets` names each picture's part under the reference string written where it belongs in
 * the state, instructions or criteria. A request with a picture or a box carries `TypeSafe-Danger-Zone-Images: true`. The
 * documented limits are checked here, before anything is sent, and a refusal names the limit.
 */
import * as v from 'valibot'
import { isCompletePng, pngSize } from '../image-runs/png'
import { systemOneResponseSchema } from './contract'
import type { JudgeAnswers, SystemOneAsset, SystemOneQuestion, SystemOneRequest } from './contract'
import { postJudge, type JudgeReply } from './transport'

/** A picture handed to a judge: `name` is its reference string, written in the state, instructions or criteria where it belongs. */
export type JudgeImage = { name: string; bytes: Uint8Array; mime: 'image/png' | 'image/jpeg' }

export type AskSystemOneInput = {
  /** The decision provider's id (`catalog.decisionProviders`): its lane in Conductor. */
  provider: string
  model: string
  state: unknown
  questions: Record<string, SystemOneQuestion>
  /** Pictures the state, instructions or criteria reference by name. */
  images?: JudgeImage[]
  /** The short plain words the AI queue shows for this call. */
  label: string
  workspaceId?: string
  signal?: AbortSignal
  timeoutMs: number
}

export type AskSystemOneResult =
  | { ok: true; model: string; answers: JudgeAnswers; usage: { input: number; output: number } }
  | { ok: false; error: string }

const MIB = 1024 * 1024

/** The documented image limits (all inclusive). Per-side bounds also bound the total pixels (280² to 1568²). */
export const SYSTEM_ONE_IMAGE_LIMITS = { side: { min: 280, max: 1568 }, fileBytes: 16 * MIB, requestBytes: 32 * MIB, referenceBytes: 1024, referencesBytes: 65_536 }

/** The header that turns pictures and box questions on, per request. */
export const DANGER_ZONE_HEADER = 'TypeSafe-Danger-Zone-Images'

/** Pictures and boxes need a pinned Jev that accepts them (Box needs 1.14); the moving alias is never sent with one. */
const UNPINNED_MODELS = new Set(['', 'jev-latest'])

const utf8 = new TextEncoder()

/** Width and height of a still PNG or a JPEG whose bytes match its type, or why it is not one. */
export function imageSize(image: JudgeImage): { width: number; height: number } | { error: string } {
  const bytes = image.bytes
  if (image.mime === 'image/png') {
    if (!isCompletePng(bytes)) return { error: `Picture ${image.name} is not a complete PNG.` }
    // an animated PNG declares acTL before its first IDAT
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
    for (let at = 8; at + 8 <= bytes.byteLength;) {
      const type = String.fromCharCode(...bytes.subarray(at + 4, at + 8))
      if (type === 'acTL') return { error: `Picture ${image.name} is an animated PNG; only still pictures are accepted.` }
      if (type === 'IDAT') break
      at += 12 + view.getUint32(at)
    }
    return pngSize(bytes)
  }
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return { error: `Picture ${image.name} is not a JPEG.` }
  for (let at = 2; at + 9 <= bytes.byteLength;) {
    if (bytes[at] !== 0xff) return { error: `Picture ${image.name} is a damaged JPEG.` }
    const marker = bytes[at + 1]
    if (marker === 0xff) { at++; continue }
    const length = (bytes[at + 2] << 8) | bytes[at + 3]
    // SOF0–SOF15 carry the frame size; C4 (DHT), C8 (JPG) and CC (DAC) share the range but are not frames
    if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
      return { height: (bytes[at + 5] << 8) | bytes[at + 6], width: (bytes[at + 7] << 8) | bytes[at + 8] }
    }
    at += 2 + length
  }
  return { error: `Picture ${image.name} is a JPEG without a frame size.` }
}

/** Why one picture breaks a per-file limit, or null when it fits. */
export function imageRefusal(image: JudgeImage): string | null {
  const { side, fileBytes } = SYSTEM_ONE_IMAGE_LIMITS
  if (image.bytes.byteLength > fileBytes) return `Picture ${image.name} is ${(image.bytes.byteLength / MIB).toFixed(1)} MiB; the judge takes at most 16 MiB per picture.`
  const size = imageSize(image)
  if ('error' in size) return size.error
  if (size.width < side.min || size.height < side.min || size.width > side.max || size.height > side.max) {
    return `Picture ${image.name} is ${size.width}×${size.height}; the judge takes ${side.min} to ${side.max} pixels per side.`
  }
  return null
}

/** How many times `reference` appears in the strings of `value`, left to right without overlap; object keys are never replaced. */
export function referenceUses(value: unknown, reference: string): number {
  if (typeof value === 'string') return value.split(reference).length - 1
  if (Array.isArray(value)) return value.reduce((sum: number, item) => sum + referenceUses(item, reference), 0)
  if (typeof value === 'object' && value !== null) return Object.values(value).reduce((sum: number, item) => sum + referenceUses(item, reference), 0)
  return 0
}

/** Every place a reference counts: the state and each question's instructions and criteria. */
function referenceSites(state: unknown, questions: Record<string, SystemOneQuestion>): unknown[] {
  return [state, ...Object.values(questions).flatMap((question) => 'criteria' in question ? [question.instructions, question.criteria] : [question.instructions])]
}

/** Names that are empty, repeated or never referenced, as a refusal; null when every picture has a usable, used name. */
export function referenceRefusal(input: { state: unknown; questions: Record<string, SystemOneQuestion>; images: JudgeImage[] }): string | null {
  const { referenceBytes, referencesBytes } = SYSTEM_ONE_IMAGE_LIMITS
  const seen = new Set<string>()
  let total = 0
  const sites = referenceSites(input.state, input.questions)
  for (const image of input.images) {
    if (!image.name.trim()) return 'A picture has an empty name; every picture needs a reference written where it belongs.'
    if (seen.has(image.name)) return `Two pictures are named ${image.name}; each needs its own reference.`
    seen.add(image.name)
    const bytes = utf8.encode(image.name).byteLength
    if (bytes > referenceBytes) return `Picture name ${image.name.slice(0, 40)}… is ${bytes} bytes; a reference is at most ${referenceBytes}.`
    total += bytes
    if (sites.every((site) => referenceUses(site, image.name) === 0)) return `Picture ${image.name} is not referenced in the state, instructions or criteria.`
  }
  if (total > referencesBytes) return `The picture names total ${total} bytes; the judge takes at most ${referencesBytes}.`
  return null
}

/** Whether a request must carry the danger-zone header: it has a picture or a box question. */
export function needsDangerZone(questions: Record<string, SystemOneQuestion>, images: JudgeImage[] = []): boolean {
  return images.length > 0 || Object.values(questions).some((question) => question.type === 'box')
}

export type SystemOneUpload = { request: SystemOneRequest; files: { part: string; image: JudgeImage }[] }

/** The JSON request and the file parts for a call with pictures, or the first limit it breaks. */
export function systemOneUpload(input: { model: string; state: unknown; questions: Record<string, SystemOneQuestion>; images: JudgeImage[] }): { ok: true; upload: SystemOneUpload } | { ok: false; error: string } {
  const named = referenceRefusal(input)
  if (named) return { ok: false, error: named }
  for (const image of input.images) {
    const refused = imageRefusal(image)
    if (refused) return { ok: false, error: refused }
  }
  const { requestBytes } = SYSTEM_ONE_IMAGE_LIMITS
  const total = input.images.reduce((sum, image) => sum + image.bytes.byteLength, 0)
  if (total > requestBytes) return { ok: false, error: `The pictures total ${(total / MIB).toFixed(1)} MiB; the judge takes at most 32 MiB per request.` }
  // every use of a reference adds its picture again; the file size is a floor for what the API's re-encode counts
  const sites = referenceSites(input.state, input.questions)
  const expanded = input.images.reduce((sum, image) => sum + image.bytes.byteLength * sites.reduce((uses: number, site) => uses + referenceUses(site, image.name), 0), 0)
  if (expanded > requestBytes) return { ok: false, error: `The pictures, counted once per reference, total ${(expanded / MIB).toFixed(1)} MiB; the judge's expanded request takes at most 32 MiB.` }
  const files = input.images.map((image, index) => ({ part: `image-${index + 1}`, image }))
  const assets: Record<string, SystemOneAsset> = Object.fromEntries(files.map(({ part, image }) => [image.name, { type: 'image', part, format: image.mime === 'image/png' ? 'png' : 'jpg' }]))
  return { ok: true, upload: { request: { model: input.model, state: input.state, assets, questions: input.questions }, files } }
}

/** The multipart body: `request` (JSON) first, then one file part per picture; refused when it is over the request limit. */
export function systemOneMultipart(upload: SystemOneUpload, boundary = `aistudio-${crypto.randomUUID()}`): { ok: true; body: Uint8Array; contentType: string } | { ok: false; error: string } {
  const chunks: Uint8Array[] = [utf8.encode(`--${boundary}\r\nContent-Disposition: form-data; name="request"\r\nContent-Type: application/json\r\n\r\n${JSON.stringify(upload.request)}\r\n`)]
  for (const { part, image } of upload.files) {
    const extension = image.mime === 'image/png' ? 'png' : 'jpg'
    chunks.push(utf8.encode(`--${boundary}\r\nContent-Disposition: form-data; name="${part}"; filename="${part}.${extension}"\r\nContent-Type: ${image.mime}\r\n\r\n`), image.bytes, utf8.encode('\r\n'))
  }
  chunks.push(utf8.encode(`--${boundary}--\r\n`))
  const size = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0)
  if (size > SYSTEM_ONE_IMAGE_LIMITS.requestBytes) return { ok: false, error: `The request is ${(size / MIB).toFixed(1)} MiB; the judge takes at most 32 MiB per request.` }
  const body = new Uint8Array(size)
  let offset = 0
  for (const chunk of chunks) { body.set(chunk, offset); offset += chunk.byteLength }
  return { ok: true, body, contentType: `multipart/form-data; boundary=${boundary}` }
}

export async function askSystemOne(input: AskSystemOneInput): Promise<AskSystemOneResult> {
  if (!input.provider.trim()) return { ok: false, error: 'No judge endpoint is set.' }
  if (Object.keys(input.questions).length === 0) return { ok: false, error: 'No questions to ask.' }
  const images = input.images ?? []
  const danger = needsDangerZone(input.questions, images)
  if (danger && UNPINNED_MODELS.has(input.model.trim())) return { ok: false, error: 'Pictures and box questions need a pinned Jev version (jev-1.14.0 for a box), not jev-latest.' }
  if (!images.length && Object.values(input.questions).some((question) => question.type === 'box')) return { ok: false, error: 'A box question needs a picture to look in.' }
  const call = { provider: input.provider, path: 'systemone', label: input.label, workspaceId: input.workspaceId, signal: input.signal, timeoutMs: input.timeoutMs, headers: danger ? { [DANGER_ZONE_HEADER]: 'true' } : undefined }
  let reply: JudgeReply
  if (images.length) {
    const upload = systemOneUpload({ model: input.model, state: input.state, questions: input.questions, images })
    if (!upload.ok) return upload
    const multipart = systemOneMultipart(upload.upload)
    if (!multipart.ok) return multipart
    reply = await postJudge({ ...call, body: multipart.body, contentType: multipart.contentType })
  } else {
    reply = await postJudge({ ...call, body: { model: input.model, state: input.state, questions: input.questions } })
  }
  if (!reply.ok) return reply
  const parsed = v.safeParse(systemOneResponseSchema, reply.body)
  if (!parsed.success) return { ok: false, error: `The judge's reply was not in the expected shape (${parsed.issues[0]?.message ?? 'unknown'}).` }
  const missing = Object.keys(input.questions).filter((id) => !(id in parsed.output.answers))
  if (missing.length) return { ok: false, error: `The judge left ${missing.length} question(s) unanswered (${missing.slice(0, 3).join(', ')}).` }
  return { ok: true, model: parsed.output.model, answers: parsed.output.answers as JudgeAnswers, usage: { input: Number(parsed.output.usage.input_tokens ?? 0), output: Number(parsed.output.usage.output_tokens ?? 0) } }
}

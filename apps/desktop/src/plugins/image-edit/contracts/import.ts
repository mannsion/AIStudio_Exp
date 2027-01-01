import * as v from 'valibot'
import type { AppPolicies } from '~/lib/policies/schema'
import { storedPictureSchema } from '~/lib/pictures/stored-schema'
import type { PictureOrigin, StoredPicture } from '~/lib/pictures/types'

/**
 * Image › Import (the only way pictures from outside come in). The plugin keeps them in the workspace's images area:
 *   import/<id>/picture.png   the picture as a PNG (the browser decoded the file and scaled it to the policy's longest edge)
 *   import/<id>/import.json   the record (ImportedPicture): file facts, status, and the picture block with vision and judge
 *   import/index.json         the gallery's catalog (ImportIndex: newest first; rebuilt from the records when it is missing)
 * Ids are time-ordered UUIDs (lib/ids.ts): newest first is id order. A picture's `PictureRef` is `{ source: 'import', ref: <id> }`.
 */
export const IMPORT_SOURCE = 'import'
export const IMPORT_ROOT = 'import'
export const IMPORT_INDEX = `${IMPORT_ROOT}/index.json`
export const importFolder = (id: string) => `${IMPORT_ROOT}/${id}/`
export const importPictureFile = (id: string) => `${IMPORT_ROOT}/${id}/picture.png`
export const importRecordFile = (id: string) => `${IMPORT_ROOT}/${id}/import.json`
/** A picture's PNG; group 1 is the id. */
export const IMPORT_PICTURE_PATH = /^import\/([^/]+)\/picture\.png$/
/** A record; group 1 is the id. */
export const IMPORT_RECORD_PATH = /^import\/([^/]+)\/import\.json$/

export const IMPORT_HOME = '/image/import'
/** Where the browser uploads one picture (multipart, see `parseImportUpload`). */
export const IMPORT_UPLOAD_URL = '/api/import/upload'
/** A picture's PNG as the browser fetches it: `?thumb=<edge>` for a thumbnail covering that many pixels. */
export const importPictureUrl = (id: string, thumb?: number) => `/api/import/${encodeURIComponent(id)}${thumb ? `?thumb=${Math.round(thumb)}` : ''}`

/** Waiting for vision and the judge, done (both answered, whatever they said), or stopped by an error or the user. */
export type ImportStatus = 'pending' | 'imported' | 'failed'
export const IMPORT_STATUSES: readonly ImportStatus[] = ['pending', 'imported', 'failed']

export type ImportedOrigin = Extract<PictureOrigin, { by: 'imported' }>

/**
 * One imported picture. `width`, `height` and `bytes` are the stored PNG's; the file as it came (format, bytes, size,
 * SHA-256, EXIF) is `picture.origin`. `folder` is the folder path the file was in, starting at the folder dropped or
 * chosen ('' for a single file).
 */
export type ImportedPicture = {
  schemaVersion: 1
  kind: 'import'
  id: string
  name: string
  folder: string
  status: ImportStatus
  error: string | null
  picture: StoredPicture & { origin: ImportedOrigin }
  width: number
  height: number
  bytes: number
  createdAt: number
  updatedAt: number
}

/** What the gallery needs of a picture, without opening its record. */
export type ImportSummary = {
  id: string
  name: string
  folder: string
  status: ImportStatus
  error: string | null
  width: number
  height: number
  bytes: number
  /** the file as it came */
  format: string
  sha256: string
  createdAt: number
  updatedAt: number
  vision: 'pending' | 'ready' | 'failed' | 'unavailable' | null
  judge: 'pending' | 'ready' | 'failed' | 'unavailable' | null
  /** the judge's quality score (0–10), once it has answered */
  quality: number | null
  /** the judge's caption (cut short) and tags, for searching */
  caption: string
  tags: string[]
  nsfw: boolean
}

export type ImportIndex = { schemaVersion: 1; kind: 'import-index'; pictures: ImportSummary[] }

/** The queue as the page shows it. */
export type ImportQueueState = { waiting: number; running: number; pending: number; failed: number }

/** What an upload answers: the picture now in the queue, or the one it duplicates (same SHA-256 of the original file), which is named so the page can say so. */
export type ImportAdded = { status: 'added' | 'duplicate'; picture: ImportSummary }

/** The fields of an upload beside the PNG (`image`): the original file's facts, read in the browser. */
export type ImportUpload = {
  name: string
  folder: string
  format: string
  bytes: number
  sha256: string
  width: number
  height: number
  taken: string | null
  camera: string | null
}

const id = v.pipe(v.string(), v.uuid())
export const importIdSchema = id
const count = v.pipe(v.number(), v.finite(), v.minValue(0))
const state = v.picklist(['pending', 'ready', 'failed', 'unavailable'])

const importedOrigin = v.strictObject({
  by: v.literal('imported'), filename: v.string(), folder: v.string(), format: v.string(), bytes: count, width: count, height: count,
  sha256: v.string(), importedAt: count, taken: v.nullable(v.string()), camera: v.nullable(v.string()),
})

const summarySchema: v.GenericSchema<ImportSummary> = v.strictObject({
  id, name: v.string(), folder: v.string(), status: v.picklist(IMPORT_STATUSES), error: v.nullable(v.string()),
  width: count, height: count, bytes: count, format: v.string(), sha256: v.string(), createdAt: count, updatedAt: count,
  vision: v.nullable(state), judge: v.nullable(state), quality: v.nullable(v.number()), caption: v.string(), tags: v.array(v.string()), nsfw: v.boolean(),
})

const recordSchema = v.strictObject({
  schemaVersion: v.literal(1), kind: v.literal('import'), id, name: v.string(), folder: v.string(),
  status: v.picklist(IMPORT_STATUSES), error: v.nullable(v.string()), picture: storedPictureSchema,
  width: count, height: count, bytes: count, createdAt: count, updatedAt: count,
})

const indexSchema = v.strictObject({ schemaVersion: v.literal(1), kind: v.literal('import-index'), pictures: v.array(summarySchema) })

/** A stored record; throws when it is not one (its origin must be an import). */
export function parseImported(value: unknown): ImportedPicture {
  const record = v.parse(recordSchema, value) as unknown as ImportedPicture
  v.parse(importedOrigin, record.picture.origin)
  return record
}

export const parseImportIndex = (value: unknown): ImportIndex => v.parse(indexSchema, value)

const clip = (text: string, length: number) => text.length > length ? text.slice(0, length) : text

/**
 * The fields of an upload, checked against the policies. Text that is too long is cut (a file's name or folder is not the
 * user's to fix); the rest must be what the browser reads: a lowercase format, whole numbers, a 64-digit SHA-256.
 */
export function parseImportUpload(form: { get(name: string): unknown }, policies: AppPolicies): ImportUpload {
  const text = (name: string) => form.get(name)
  const whole = (name: string) => {
    const value = Number(text(name))
    if (!Number.isInteger(value) || value < 0) throw new Error(`Send "${name}" as a whole number.`)
    return value
  }
  const name = text('name')
  if (typeof name !== 'string' || !name.trim()) throw new Error('Send the picture\'s file name as "name".')
  const folder = text('folder')
  if (folder !== null && folder !== undefined && typeof folder !== 'string') throw new Error('Send "folder" as text.')
  const format = String(text('format') ?? '').toLowerCase()
  if (!/^[a-z0-9]{1,16}$/.test(format)) throw new Error('Send the original file\'s format (png, jpeg, webp…) as "format".')
  const sha256 = String(text('sha256') ?? '').toLowerCase()
  if (!/^[0-9a-f]{64}$/.test(sha256)) throw new Error('Send the SHA-256 of the original file as "sha256".')
  const width = whole('width')
  const height = whole('height')
  if (!width || !height) throw new Error('The original picture has no size.')
  const optional = (field: string, limit: number) => {
    const value = text(field)
    return typeof value === 'string' && value.trim() ? clip(value.trim(), limit) : null
  }
  const limits = policies.validation
  return {
    name: clip(name.trim(), limits.nameChars), folder: clip(typeof folder === 'string' ? folder.trim().replace(/^\/+|\/+$/g, '') : '', limits.pathChars),
    format, bytes: whole('bytes'), sha256, width, height, taken: optional('taken', 64), camera: optional('camera', limits.nameChars),
  }
}

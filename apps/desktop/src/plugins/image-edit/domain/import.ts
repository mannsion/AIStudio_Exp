import type { PictureMetadata, PictureRef } from '~/lib/pictures/types'
import { IMPORT_SOURCE, type ImportedPicture, type ImportStatus, type ImportSummary } from '../contracts/import'

/** Pure logic of Image › Import, shared by the server store, the gallery and the picker. */

export const importRef = (id: string): PictureRef => ({ source: IMPORT_SOURCE, ref: id })

const CAPTION_CHARS = 240
const TAG_COUNT = 24

/** The gallery's line for a record. */
export function summarizeImport(record: ImportedPicture): ImportSummary {
  const { origin, vision, judge } = record.picture
  const ready = judge?.state === 'ready' ? judge : null
  return {
    id: record.id, name: record.name, folder: record.folder, status: record.status, error: record.error,
    width: record.width, height: record.height, bytes: record.bytes, format: origin.format, sha256: origin.sha256,
    createdAt: record.createdAt, updatedAt: record.updatedAt,
    vision: vision?.state ?? null, judge: judge?.state ?? null,
    quality: ready ? ready.quality.score : null,
    caption: ready ? ready.caption.slice(0, CAPTION_CHARS) : '',
    tags: ready ? ready.tags.slice(0, TAG_COUNT) : [],
    nsfw: ready?.nsfw ?? false,
  }
}

/** Everything about an imported picture, as it travels (the adapter's answer). */
export function importMetadata(record: ImportedPicture): PictureMetadata {
  return {
    schema: 'aistudio.picture/1', ref: importRef(record.id), label: record.name,
    width: record.width, height: record.height, bytes: record.bytes, contentType: 'image/png', createdAt: record.createdAt, made: null,
    ...record.picture,
  }
}

export const newestFirst = (a: ImportSummary, b: ImportSummary) => a.id < b.id ? 1 : a.id > b.id ? -1 : 0

export type ImportFilter = { status: ImportStatus | 'all'; /** a folder path (its sub-folders count too), or null for all */ folder: string | null; query: string }
export const NO_FILTER: ImportFilter = { status: 'all', folder: null, query: '' }

export const inFolder = (folder: string, within: string) => folder === within || folder.startsWith(`${within}/`)

/** Words match when each is found in the name, folder, caption or tags (case-insensitive). */
export function matchesQuery(item: ImportSummary, query: string): boolean {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return true
  const text = `${item.name}\n${item.folder}\n${item.caption}\n${item.tags.join(' ')}`.toLowerCase()
  return words.every((word) => text.includes(word))
}

export function filterImports(list: readonly ImportSummary[], filter: ImportFilter): ImportSummary[] {
  return list.filter((item) =>
    (filter.status === 'all' || item.status === filter.status)
    && (filter.folder === null || inFolder(item.folder, filter.folder))
    && matchesQuery(item, filter.query))
}

/** How many pictures each status has among `list`. */
export function countByStatus(list: readonly ImportSummary[]): Record<ImportStatus | 'all', number> {
  const counts = { all: list.length, pending: 0, imported: 0, failed: 0 }
  for (const item of list) counts[item.status]++
  return counts
}

/** Every folder path with the pictures in it and below, alphabetical (a path's parents are listed too). */
export function importFolders(list: readonly ImportSummary[]): { folder: string; count: number }[] {
  const counts = new Map<string, number>()
  for (const item of list) {
    if (!item.folder) continue
    const parts = item.folder.split('/')
    for (let end = 1; end <= parts.length; end++) {
      const path = parts.slice(0, end).join('/')
      counts.set(path, (counts.get(path) ?? 0) + 1)
    }
  }
  return [...counts].map(([folder, count]) => ({ folder, count })).sort((a, b) => a.folder.localeCompare(b.folder))
}

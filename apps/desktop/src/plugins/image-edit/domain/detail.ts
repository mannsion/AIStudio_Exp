import type { RunParameters } from '~/lib/image-inference/loras'
import { DETAIL_MAX_REFERENCES, type DetailOrigin, type DetailReference, type DetailRequest, type DetailSession, type DetailSessionSummary, type DetailVersion } from '../contracts/detail'

/**
 * A Detail session's rules, pure: every function takes a session and returns the next one (nothing is changed in place),
 * and throws an Error in plain words for a move that cannot be made. The store (server/detail/detail-store.ts) does the
 * reading and writing. The picture's history is `parentId` lineage; `main` says which version is the picture now, `original`
 * is the first one and is never thrown out.
 */

type Picture = { width: number; height: number; bytes: number }

const clip = (text: string, length: number) => text.length > length ? `${text.slice(0, length - 1).trimEnd()}…` : text

// ---- Reference names and `{{name}}` tags --------------------------------------------------------------

export const REFERENCE_NAME_CHARS = 32
const WORD = /^[\p{L}\p{N}_-]+$/u
/** A tag in an instruction: `{{hat}}`. */
const TAG = /\{\{([^{}]*)\}\}/g

const sameName = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase()

/** Why a reference name cannot be used (a plain sentence), or null when it can; `others` are the session's other references. */
export function referenceNameProblem(name: string, others: readonly { name: string }[]): string | null {
  const text = name.trim()
  if (!text) return 'Give the reference a name.'
  if (text.length > REFERENCE_NAME_CHARS) return `A reference name has at most ${REFERENCE_NAME_CHARS} characters.`
  if (!WORD.test(text)) return `"${text}" is not a usable name: use letters, digits, - and _ only (no spaces), as in {{red-hat}}.`
  const taken = others.find((other) => sameName(other.name, text))
  return taken ? `A reference named ${taken.name} exists; names are different in more than their capitals.` : null
}

/** A label or file name made into a name that is safe to write as `{{name}}`: words joined by "-", at most 32 characters. */
export function wordSafe(text: string, fallback = 'picture'): string {
  const safe = text.trim().replace(/[^\p{L}\p{N}_-]+/gu, '-').replace(/-{2,}/g, '-').replace(/^[-_]+|[-_]+$/g, '').slice(0, REFERENCE_NAME_CHARS).replace(/[-_]+$/g, '')
  return safe || fallback
}

/** A short name made from a picture's label or file name for `{{name}}`: its first three words, lowercase ("Red baseball cap product shot" → "red-baseball-cap"). */
export function nameFromLabel(label: string): string {
  return wordSafe(label.replace(/\.(png|jpe?g|webp|gif|bmp)$/i, '').toLowerCase().split(/[^\p{L}\p{N}]+/u).filter(Boolean).slice(0, 3).join('-'))
}

/** `base` if no name in `taken` is the same, else `base-2`, `base-3`… (within the name limit). */
export function uniqueName(base: string, taken: Iterable<string>): string {
  const used = new Set([...taken].map((name) => name.trim().toLowerCase()))
  const root = wordSafe(base)
  if (!used.has(root.toLowerCase())) return root
  for (let n = 2; ; n++) {
    const suffix = `-${n}`
    const name = `${root.slice(0, REFERENCE_NAME_CHARS - suffix.length)}${suffix}`
    if (!used.has(name.toLowerCase())) return name
  }
}

const listNames = (references: readonly DetailReference[]) =>
  references.length ? `The references are: ${references.map((reference) => reference.name).join(', ')}.` : 'This session has no references yet: add one first.'

/** The reference a name or `{{name}}` means; throws a sentence when the session has none by that name. */
export function referenceNamed(references: readonly DetailReference[], name: string): DetailReference {
  const text = name.trim().replace(/^\{\{\s*|\s*\}\}$/g, '')
  const found = references.find((reference) => sameName(reference.name, text))
  if (!found) throw new Error(`There is no reference named "${text}". ${listNames(references)}`)
  return found
}

/**
 * The instruction Qwen gets and the references it uses. The main picture is image 1; each `{{name}}` is the reference's
 * slot, `<image2>` … `<image8>` in order of first mention (the wording the Video Studio's edits use), the same reference
 * mentioned again being the same slot. Throws a sentence for a name the session does not have and for more than 7.
 */
export function slotsFor(instruction: string, references: readonly DetailReference[]): { instruction: string; used: DetailReference[] } {
  const { used, unknown } = instructionReferences(instruction, references)
  if (unknown.length) referenceNamed(references, unknown[0]!)
  if (used.length > DETAIL_MAX_REFERENCES) throw new Error(`This instruction names ${used.length} references; a run uses at most ${DETAIL_MAX_REFERENCES}. Name fewer of them.`)
  return {
    instruction: instruction.replace(TAG, (_all, name: string) => `<image${used.findIndex((item) => item.id === referenceNamed(references, name).id) + 2}>`),
    used,
  }
}

/**
 * The references an instruction names, as image 2, 3… in order of first mention, and the names it uses that are no
 * reference of the session; never throws (the instruction bar shows both while the user types; `slotsFor` refuses them).
 */
export function instructionReferences(instruction: string, references: readonly DetailReference[]): { used: DetailReference[]; unknown: string[] } {
  const used: DetailReference[] = []
  const unknown: string[] = []
  for (const match of instruction.matchAll(TAG)) {
    const name = (match[1] ?? '').trim()
    const found = references.find((reference) => sameName(reference.name, name))
    if (found) { if (!used.some((item) => item.id === found.id)) used.push(found) }
    else if (!unknown.some((item) => sameName(item, name))) unknown.push(name)
  }
  return { used, unknown }
}

/** A queued version's references again, by id, with the name each had when it was queued (a rename or a removal since must not change the run). */
export function recordedReferences(used: readonly { id: string; name: string }[], references: readonly DetailReference[]): DetailReference[] {
  return used.map((item) => {
    const found = references.find((reference) => reference.id === item.id)
    if (!found) throw new Error(`The reference ${item.name} this version uses was removed.`)
    return { ...found, name: item.name }
  })
}

// ---- Versions and the main picture --------------------------------------------------------------------

const isActive = (version: DetailVersion) => version.status === 'queued' || version.status === 'running'

export function findVersion(session: DetailSession, versionId: string | null): DetailVersion | undefined {
  return versionId === null ? undefined : session.versions.find((version) => version.id === versionId)
}

export function requireVersion(session: DetailSession, versionId: string): DetailVersion {
  const version = findVersion(session, versionId)
  if (!version) throw new Error('That version no longer exists.')
  return version
}

function requireFinished(session: DetailSession, versionId: string): DetailVersion {
  const version = requireVersion(session, versionId)
  if (version.status !== 'complete' || !version.image) throw new Error('That version has no picture yet.')
  return version
}

const replaceVersion = (session: DetailSession, versionId: string, change: (version: DetailVersion) => DetailVersion, now = Date.now()): DetailSession => ({
  ...session, versions: session.versions.map((version) => version.id === versionId ? change(version) : version), updatedAt: now,
})

/** What a version is called when the caller gave no label. */
export function defaultLabel(request: DetailRequest): string {
  switch (request.operation) {
    case 'edit': return clip(request.instruction.replace(/\s+/g, ' ').trim(), 80)
    case 'move': return `Move: ${request.move.move}`
    case 'enhance': return `Enhanced to ${request.size}`
    case 'resize': return `Resized to ${request.size}`
    case 'decompose': return `Split into ${request.layers} RGBA layers`
  }
}

export function newSession(input: { id: string; name: string; description?: string; setup?: DetailSession['setup']; now?: number }): DetailSession {
  const now = input.now ?? Date.now()
  return {
    schemaVersion: 1, kind: 'edit-detail', id: input.id, name: input.name, description: input.description ?? '', main: null, original: null,
    versions: [], references: [], setup: input.setup ?? { model: '', loras: [] }, createdAt: now, updatedAt: now,
  }
}

/** The sessions page's line for a session. */
export function summarize(session: DetailSession): DetailSessionSummary {
  const main = findVersion(session, session.main)
  return {
    id: session.id, name: session.name, description: session.description,
    main: main?.image ? { versionId: main.id, width: main.image.width, height: main.image.height } : null,
    versions: session.versions.filter((version) => version.status === 'complete').length,
    references: session.references.length,
    queued: session.versions.filter(isActive).length,
    createdAt: session.createdAt, updatedAt: session.updatedAt,
  }
}

/** A picture brought in as a version from nowhere: an `original` with no parent. */
export function importedVersion(input: { id: string; label: string; origin: DetailOrigin; image: Picture; by?: 'user' | 'agent'; now?: number }): DetailVersion {
  const now = input.now ?? Date.now()
  return {
    id: input.id, parentId: null, operation: 'original', status: 'complete', label: input.label, request: null, used: [], batch: null,
    by: input.by ?? 'user', origin: input.origin, workflow: null, parameters: {}, image: input.image, error: null, createdAt: now, startedAt: now, finishedAt: now,
  }
}

/** The imported picture becomes the main one (the session's original when it has none yet). */
export function withImportedMain(session: DetailSession, version: DetailVersion): DetailSession {
  return { ...session, versions: [...session.versions, version], main: version.id, original: session.original ?? version.id, updatedAt: Date.now() }
}

/** Adds versions as queued. Each must start from a finished version of this session. */
export function addQueued(session: DetailSession, versions: readonly DetailVersion[], limit = Infinity): DetailSession {
  if (session.versions.length + versions.length > limit) throw new Error(`A session holds at most ${limit} versions. Throw some out first.`)
  for (const version of versions) {
    if (version.status !== 'queued') throw new Error('New work starts queued.')
    if (!version.parentId) throw new Error('Queued work needs a version to start from.')
    requireFinished(session, version.parentId)
  }
  return { ...session, versions: [...session.versions, ...versions], updatedAt: Date.now() }
}

export function markRunning(session: DetailSession, versionId: string, planned: { workflow: string; parameters: RunParameters }, now = Date.now()): DetailSession {
  if (requireVersion(session, versionId).status !== 'queued') throw new Error('Only queued work can start.')
  return replaceVersion(session, versionId, (item) => ({ ...item, status: 'running', workflow: planned.workflow, parameters: planned.parameters, error: null, startedAt: now, finishedAt: null }), now)
}

/**
 * A run finished with a picture. A version that was not one of several variations (no `batch`) and was made from the
 * picture that is main still becomes the main picture (Undo takes it back); variations are the user's or the agent's to pick from.
 */
export function markComplete(session: DetailSession, versionId: string, image: Picture, recorded: RunParameters, now = Date.now()): DetailSession {
  const version = requireVersion(session, versionId)
  if (!isActive(version)) throw new Error('This run is no longer active.')
  const done = replaceVersion(session, versionId, (item) => ({
    ...item, status: 'complete', parameters: { ...item.parameters, ...recorded }, image, error: null, startedAt: item.startedAt ?? now, finishedAt: now,
  }), now)
  return version.batch === null && version.parentId !== null && version.parentId === session.main ? { ...done, main: versionId } : done
}

export function markFailed(session: DetailSession, versionId: string, status: 'failed' | 'cancelled', error: string | null, now = Date.now()): DetailSession {
  if (!isActive(requireVersion(session, versionId))) return session
  return replaceVersion(session, versionId, (item) => ({ ...item, status, error, finishedAt: now }), now)
}

/** A failed or cancelled version goes back to the queue as it was made. */
export function requeue(session: DetailSession, versionId: string, now = Date.now()): DetailSession {
  const version = requireVersion(session, versionId)
  if (version.status !== 'failed' && version.status !== 'cancelled') throw new Error('Only failed or stopped work can run again.')
  requireFinished(session, version.parentId ?? '')
  return replaceVersion(session, versionId, (item) => ({ ...item, status: 'queued', workflow: null, parameters: {}, error: null, startedAt: null, finishedAt: null }), now)
}

/** The version becomes the main picture. */
export function makeMain(session: DetailSession, versionId: string): DetailSession {
  requireFinished(session, versionId)
  return session.main === versionId ? session : { ...session, main: versionId, updatedAt: Date.now() }
}

/** The version Undo goes back to: the finished parent of the main picture, or null when there is none. */
export function undoTarget(session: DetailSession): string | null {
  const parent = findVersion(session, findVersion(session, session.main)?.parentId ?? null)
  return parent && parent.status === 'complete' && parent.image ? parent.id : null
}

/** Moves the main picture back to its parent. */
export function undoMain(session: DetailSession): DetailSession {
  const target = undoTarget(session)
  if (!target) throw new Error('There is nothing to undo: the main picture has no earlier version.')
  return { ...session, main: target, updatedAt: Date.now() }
}

/**
 * Throws versions out. Never the session's original, and never work that still runs or starts from them (stop it first).
 * Their children move up to their nearest parent that stays; a main picture that goes becomes its nearest surviving
 * ancestor, else the original, else the newest finished version.
 */
export function discardVersions(session: DetailSession, versionIds: readonly string[]): { session: DetailSession; removed: string[] } {
  const ids = new Set(versionIds)
  if (!ids.size) return { session, removed: [] }
  for (const id of ids) {
    const version = requireVersion(session, id)
    if (id === session.original) throw new Error('The original picture stays. Make another version main instead.')
    if (isActive(version)) throw new Error('Stop that work before throwing it out.')
  }
  if (session.versions.some((version) => isActive(version) && version.parentId !== null && ids.has(version.parentId))) throw new Error('Work is queued from that version: stop it first.')
  const parents = new Map(session.versions.map((version) => [version.id, version.parentId]))
  const survivor = (parent: string | null): string | null => {
    let current = parent
    while (current && ids.has(current)) current = parents.get(current) ?? null
    return current
  }
  const versions = session.versions.filter((version) => !ids.has(version.id)).map((version) =>
    version.parentId && ids.has(version.parentId) ? { ...version, parentId: survivor(version.parentId) } : version)
  let main = session.main
  if (main && ids.has(main)) main = survivor(parents.get(main) ?? null) ?? session.original ?? versions.findLast((version) => version.status === 'complete' && version.image)?.id ?? null
  return { session: { ...session, versions, main, updatedAt: Date.now() }, removed: [...ids] }
}

/** The session emptied (Reset): every version goes, the main picture and the original included, so a new main picture can be dropped; the references stay. Work is stopped by the caller first. */
export function emptyVersions(session: DetailSession): { session: DetailSession; removed: string[] } {
  return { session: { ...session, versions: [], main: null, original: null, updatedAt: Date.now() }, removed: session.versions.map((version) => version.id) }
}

// ---- References ---------------------------------------------------------------------------------------

export function addReference(session: DetailSession, reference: DetailReference, limit = Infinity): DetailSession {
  if (session.references.length >= limit) throw new Error(`A session holds at most ${limit} references. Remove some first.`)
  const problem = referenceNameProblem(reference.name, session.references)
  if (problem) throw new Error(problem)
  return { ...session, references: [...session.references, reference], updatedAt: Date.now() }
}

function requireReference(session: DetailSession, referenceId: string): DetailReference {
  const found = session.references.find((reference) => reference.id === referenceId)
  if (!found) throw new Error('That reference no longer exists.')
  return found
}

const replaceReference = (session: DetailSession, referenceId: string, change: (reference: DetailReference) => DetailReference): DetailSession => ({
  ...session, references: session.references.map((reference) => reference.id === referenceId ? change(reference) : reference), updatedAt: Date.now(),
})

/** Renames a reference; `{{old}}` in work already queued keeps meaning it (a queued version records the name it used). */
export function renameReference(session: DetailSession, referenceId: string, name: string): DetailSession {
  requireReference(session, referenceId)
  const text = name.trim()
  const problem = referenceNameProblem(text, session.references.filter((reference) => reference.id !== referenceId))
  if (problem) throw new Error(problem)
  return replaceReference(session, referenceId, (reference) => ({ ...reference, name: text }))
}

export function setReferenceNote(session: DetailSession, referenceId: string, note: string): DetailSession {
  requireReference(session, referenceId)
  return replaceReference(session, referenceId, (reference) => ({ ...reference, note }))
}

/** Takes a reference out; work still queued that uses it fails with a sentence when it runs. */
export function removeReference(session: DetailSession, referenceId: string): DetailSession {
  requireReference(session, referenceId)
  return { ...session, references: session.references.filter((reference) => reference.id !== referenceId), updatedAt: Date.now() }
}

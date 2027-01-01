import type { RunParameters } from '~/lib/image-inference/loras'
import type { StoredPicture } from '~/lib/pictures/types'
import type {
  EditKeep, EditOrigin, EditRequest, EditStack, EditStackFilter, EditStackSummary, EditVersion,
} from '../contracts/types'

/**
 * A stack's rules, pure: every function takes a stack and returns the next one (nothing is changed in place), and throws
 * an Error in plain words for a move that cannot be made. The store (server/edit-store.ts) does the reading and writing.
 */

type Picture = { width: number; height: number; bytes: number }

const clip = (text: string, length: number) => text.length > length ? `${text.slice(0, length - 1).trimEnd()}…` : text

/** What a version is called when the caller gave no label (first 80 characters of an instruction, else what was done). */
export function defaultLabel(request: EditRequest): string {
  switch (request.operation) {
    case 'edit': return clip(request.instruction.replace(/\s+/g, ' ').trim(), 80)
    case 'fill': return `Filled to ${request.size}`
    case 'resize': return `Resized to ${request.size}`
    case 'enhance': return `Enhanced to ${request.size}`
  }
}

const isActive = (version: EditVersion) => version.status === 'queued' || version.status === 'running'
/** An improved version that goes when its picture changes: finished, or stopped by the change itself (failed ones stay to read). */
const goesWithPicture = (version: EditVersion) => version.improved && (version.status === 'complete' || version.status === 'cancelled')

export function findVersion(stack: EditStack, versionId: string): EditVersion | undefined {
  return stack.versions.find((version) => version.id === versionId)
}

export function requireVersion(stack: EditStack, versionId: string): EditVersion {
  const version = findVersion(stack, versionId)
  if (!version) throw new Error('That version no longer exists.')
  return version
}

export const IMPROVED_EDIT = 'An improved version cannot be edited: edit the picture it improves.'

function requireFinished(stack: EditStack, versionId: string): EditVersion {
  const version = requireVersion(stack, versionId)
  if (version.status !== 'complete' || !version.image) throw new Error('That version has no picture yet.')
  return version
}

const replaceVersion = (stack: EditStack, versionId: string, change: (version: EditVersion) => EditVersion, now = Date.now()): EditStack => ({
  ...stack, versions: stack.versions.map((version) => version.id === versionId ? change(version) : version), updatedAt: now,
})

/** A new stack: one complete version, the original, which is also the pick. */
export function newStack(input: { id: string; versionId: string; name: string; origin: EditOrigin; image: Picture; picture?: StoredPicture; now?: number }): EditStack {
  const now = input.now ?? Date.now()
  const original: EditVersion = {
    id: input.versionId, parentId: null, operation: 'original', status: 'complete', label: input.name, request: null, then: 'none',
    improved: false, batch: null, by: 'user', workflow: null, parameters: {}, image: input.image, error: null, createdAt: now, startedAt: now, finishedAt: now,
    ...input.picture ? { picture: input.picture } : {},
  }
  return {
    schemaVersion: 1, kind: 'edit-stack', id: input.id, name: input.name, origin: input.origin,
    original: original.id, pick: original.id, versions: [original], createdAt: now, updatedAt: now,
  }
}

/** The gallery's line for a stack: its pick's picture, how many versions are done, how many wait or run, how many failed. */
export function summarize(stack: EditStack): EditStackSummary {
  const pick = findVersion(stack, stack.pick)
  return {
    id: stack.id, name: stack.name, origin: stack.origin.by,
    face: pick?.image ? { versionId: pick.id, width: pick.image.width, height: pick.image.height } : null,
    original: stack.original,
    versions: stack.versions.filter((version) => version.status === 'complete' && !version.improved).length,
    improved: stack.versions.filter((version) => version.status === 'complete' && version.improved).length,
    queued: stack.versions.filter((version) => version.status === 'queued' || version.status === 'running').length,
    failed: stack.versions.filter((version) => version.status === 'failed').length,
    createdAt: stack.createdAt, updatedAt: stack.updatedAt,
  }
}

/** Adds versions as queued. Each must name a parent that is a finished version of this stack. */
export function addQueued(stack: EditStack, versions: readonly EditVersion[], limit = Infinity): EditStack {
  if (stack.versions.length + versions.length > limit) throw new Error(`A stack holds at most ${limit} versions. Throw some out first.`)
  for (const version of versions) {
    if (version.status !== 'queued') throw new Error('New work starts queued.')
    if (!version.parentId) throw new Error('Queued work needs a version to start from.')
    if (requireFinished(stack, version.parentId).improved) throw new Error(IMPROVED_EDIT)
  }
  return { ...stack, versions: [...stack.versions, ...versions], updatedAt: Date.now() }
}

/** A queued version starts: its workflow and the parameters planned for it. */
export function markRunning(stack: EditStack, versionId: string, planned: { workflow: string; parameters: RunParameters }, now = Date.now()): EditStack {
  const version = requireVersion(stack, versionId)
  if (version.status !== 'queued') throw new Error('Only queued work can start.')
  return replaceVersion(stack, versionId, (item) => ({ ...item, status: 'running', workflow: planned.workflow, parameters: planned.parameters, error: null, startedAt: now, finishedAt: null }), now)
}

/** A run finished with a picture; its recorded parameters are added over the planned ones. */
export function markComplete(stack: EditStack, versionId: string, image: Picture, recorded: RunParameters, now = Date.now()): EditStack {
  const version = requireVersion(stack, versionId)
  if (version.status !== 'queued' && version.status !== 'running') throw new Error('This run is no longer active.')
  return replaceVersion(stack, versionId, (item) => ({
    ...item, status: 'complete', parameters: { ...item.parameters, ...recorded }, image, error: null, startedAt: item.startedAt ?? now, finishedAt: now,
  }), now)
}

export function markFailed(stack: EditStack, versionId: string, status: 'failed' | 'cancelled', error: string | null, now = Date.now()): EditStack {
  const version = requireVersion(stack, versionId)
  if (version.status !== 'queued' && version.status !== 'running') return stack
  return replaceVersion(stack, versionId, (item) => ({ ...item, status, error, finishedAt: now }), now)
}

/** A failed or cancelled version goes back to the queue as it was made. */
export function requeue(stack: EditStack, versionId: string, now = Date.now()): EditStack {
  const version = requireVersion(stack, versionId)
  if (version.status !== 'failed' && version.status !== 'cancelled') throw new Error('Only failed or stopped work can run again.')
  requireFinished(stack, version.parentId ?? '')
  return replaceVersion(stack, versionId, (item) => ({ ...item, status: 'queued', workflow: null, parameters: {}, error: null, startedAt: null, finishedAt: null }), now)
}

/** The version becomes the stack's pick: its face in the gallery. */
export function pickVersion(stack: EditStack, versionId: string): EditStack {
  if (requireFinished(stack, versionId).improved) throw new Error('An improved version cannot be picked: it is an output, not part of the history.')
  return stack.pick === versionId ? stack : { ...stack, pick: versionId, updatedAt: Date.now() }
}

/**
 * The version becomes the original (and the pick). With `replace` the old original is deleted too: the new original's
 * parent is cleared and every other child of the old original now comes from the new one. `removed` lists deleted versions.
 */
export function makeOriginal(stack: EditStack, versionId: string, replace: boolean): { stack: EditStack; removed: string[] } {
  requireFinished(stack, versionId)
  const old = stack.original
  // the picture changed, so its improved versions go; one made the original stops being improved
  const dropped = new Set(stack.versions.filter((version) => goesWithPicture(version) && version.id !== versionId).map((version) => version.id))
  const kept = stack.versions.filter((version) => !dropped.has(version.id)).map((version) => version.id === versionId ? { ...version, improved: false } : version)
  const next: EditStack = { ...stack, versions: kept, original: versionId, pick: versionId, updatedAt: Date.now() }
  // other work still queued or running from the old original needs its picture: then it stays (an original no longer)
  const waiting = stack.versions.some((version) => version.id !== versionId && version.parentId === old && (version.status === 'queued' || version.status === 'running'))
  if (!replace || old === versionId || waiting) return { stack: next, removed: [...dropped] }
  return {
    stack: {
      ...next,
      versions: next.versions.filter((version) => version.id !== old).map((version) =>
        version.id === versionId ? { ...version, parentId: null } : version.parentId === old ? { ...version, parentId: versionId } : version),
    },
    removed: [old, ...dropped],
  }
}

/**
 * The picture is about to change (an edit, fill, resize or an enhancement that becomes the original): every complete
 * improved version goes, and those the change cancelled. Queued or running ones are cancelled by the caller (the jobs layer).
 */
export function dropImproved(stack: EditStack): { stack: EditStack; removed: string[] } {
  const removed = stack.versions.filter(goesWithPicture).map((version) => version.id)
  if (!removed.length) return { stack, removed }
  return discardImproved(stack, removed)
}

const discardImproved = (stack: EditStack, removed: string[]) => {
  const gone = new Set(removed)
  return { stack: { ...stack, versions: stack.versions.filter((version) => !gone.has(version.id)), updatedAt: Date.now() }, removed }
}

/** What a finished version asked for (`then`): nothing, pick, become the original, or replace the original. */
export function applyThen(stack: EditStack, versionId: string): { stack: EditStack; removed: string[] } {
  const version = requireVersion(stack, versionId)
  if (version.then === 'pick') return { stack: pickVersion(stack, versionId), removed: [] }
  if (version.then === 'original') return makeOriginal(stack, versionId, false)
  if (version.then === 'replace') return makeOriginal(stack, versionId, true)
  return { stack, removed: [] }
}

/**
 * Throws versions out. Never the original, and never work that still runs (stop it first). Their children move up to
 * their parent; a pick that goes becomes the newest finished version, else the original.
 */
export function discardVersions(stack: EditStack, versionIds: readonly string[]): { stack: EditStack; removed: string[] } {
  const ids = new Set(versionIds)
  if (!ids.size) return { stack, removed: [] }
  for (const id of ids) {
    const version = requireVersion(stack, id)
    if (id === stack.original) throw new Error('Make another version the original first.')
    if (version.status === 'queued' || version.status === 'running') throw new Error('Stop that work before throwing it out.')
  }
  // throwing out a picture an improved version was made from changes the picture: its improved versions go with it
  const parentOfImproved = stack.versions.some((version) => version.improved && version.parentId !== null && ids.has(version.parentId) && !ids.has(version.id))
  if (parentOfImproved) for (const version of stack.versions) if (goesWithPicture(version)) ids.add(version.id)
  const parents = new Map(stack.versions.map((version) => [version.id, version.parentId]))
  // the nearest ancestor that stays
  const survivor = (parent: string | null): string | null => {
    let current = parent
    while (current && ids.has(current)) current = parents.get(current) ?? null
    return current
  }
  const versions = stack.versions.filter((version) => !ids.has(version.id)).map((version) =>
    version.parentId && ids.has(version.parentId) ? { ...version, parentId: survivor(version.parentId) } : version)
  let pick = stack.pick
  if (ids.has(pick)) pick = versions.findLast((version) => version.status === 'complete' && version.image && !version.improved)?.id ?? stack.original
  return { stack: { ...stack, versions, pick, updatedAt: Date.now() }, removed: [...ids] }
}

/**
 * Keeps only the original (with "pick", the pick too) and throws every other version out, improved ones included. Work
 * still queued or running stays, with the versions it starts from or refers to (`needed` adds those of work on other
 * stacks), so it can finish; `left` counts the versions kept besides what was asked. With "original" the original is the
 * face again.
 */
export function prune(stack: EditStack, keep: EditKeep, needed: ReadonlySet<string> = new Set()): { stack: EditStack; removed: string[]; left: number } {
  const stays = new Set([stack.original, ...(keep === 'pick' ? [stack.pick] : []), ...needed])
  for (const version of stack.versions) {
    if (!isActive(version)) continue
    stays.add(version.id)
    if (version.parentId) stays.add(version.parentId)
    if (version.request?.operation === 'edit' && version.request.reference) stays.add(version.request.reference.versionId)
    if (version.request?.operation === 'edit' && version.request.control?.picture) stays.add(version.request.control.picture.versionId)
  }
  const { stack: next, removed } = discardVersions(stack, stack.versions.filter((version) => !stays.has(version.id)).map((version) => version.id))
  const pick = keep === 'original' ? next.original : next.pick
  const left = next.versions.filter((version) => version.id !== next.original && version.id !== pick).length
  return { stack: pick === next.pick ? next : { ...next, pick, updatedAt: Date.now() }, removed, left }
}

/** The gallery's filters over its summaries, then a name search (case-insensitive). */
export function filterStacks(summaries: readonly EditStackSummary[], filter: EditStackFilter = 'all', query = ''): EditStackSummary[] {
  const needle = query.trim().toLowerCase()
  return summaries.filter((item) => {
    if (needle && !item.name.toLowerCase().includes(needle)) return false
    switch (filter) {
      case 'all': return true
      case 'file': case 'split': return item.origin === filter
      case 'library': return item.origin === 'library' || item.origin === 'picture'
      case 'edited': return item.versions > 1
      case 'queued': return item.queued > 0
      case 'failed': return item.failed > 0
    }
  })
}

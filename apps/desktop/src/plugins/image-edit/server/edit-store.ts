import * as v from 'valibot'
import type { AppPolicies } from '~/lib/policies/schema'
import { desktopBootstrap } from '~/lib/policies/bootstrap'
import type { RunParameters } from '~/lib/image-inference/loras'
import { uuidv7 } from '~/lib/ids'
import { copiedPicture } from '~/lib/pictures/carry'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import type { SavedImage } from '~/server/image-runs/runner'
import { queueVision } from '~/server/vision'
import { thumbnail, thumbnailCache } from '~/server/image-runs/thumbnail'
import { readPolicies } from '~/server/policies/store'
import { createAssetDocuments, validateAssetChange } from '~/server/storage/asset-validation'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { activeFileStore } from '~/server/workspaces/session'
import type { EditBoard, EditBoardSummary, EditImport, EditIndex, EditKeep, EditSetup, EditStack, EditStackSummary, EditVersion, EditWork } from '../contracts/types'
import { boardFile, boardFolder, EDIT_BOARDS, indexFile, stackFile, stackFolder, versionImage, versionThumb } from '../contracts/storage'
import { createEditValidation, editIdSchema } from '../contracts/validation'
import { editRequestReads, editRunPicture, editVersionMetadata } from '../domain/picture'
import * as stacks from '../domain/stacks'
import type { EditStore } from './context'
import './edit-pictures'

const JPEG_SIGNATURE = [0xff, 0xd8, 0xff]
const clip = (text: string, length: number) => text.length > length ? text.slice(0, length) : text
const newestFirst = (a: EditStackSummary, b: EditStackSummary) => a.id < b.id ? 1 : a.id > b.id ? -1 : 0

function createBoundEditStore(source: FileStore, policies: AppPolicies) {
  const validation = createEditValidation(policies)
  const stored = createEditValidation(null)
  const files = () => createFiles(source)
  const documents = createAssetDocuments(files)
  const MAX_DOCUMENT_BYTES = policies.storage.sessionBytes
  const MAX_INDEX_BYTES = policies.storage.indexBytes
  const MAX_IMPORT_BYTES = Math.min(policies.edit.import.maxBytes, desktopBootstrap.storage.binaryReadBytes)
  // a result can be bigger than an import (an enhanced picture), up to the scratchpad's own image ceiling
  const MAX_RESULT_BYTES = Math.min(Math.max(policies.edit.import.maxBytes, policies.storage.scratchImageBytes), desktopBootstrap.storage.binaryReadBytes)
  // an original's label is its name, so a name stays within both bounds
  const nameChars = Math.min(policies.validation.nameChars, policies.validation.labelChars)
  const ids = (boardId: string, stackId?: string, versionId?: string) => {
    v.parse(editIdSchema, boardId)
    if (stackId !== undefined) v.parse(editIdSchema, stackId)
    if (versionId !== undefined) v.parse(editIdSchema, versionId)
  }

  async function readBoard(boardId: string): Promise<EditBoard | null> {
    ids(boardId)
    const value = await documents.read(boardFile(boardId))
    if (!value) return null
    const board = stored.parseEditBoard(value)
    if (board.id !== boardId) throw new Error('Board identity does not match its folder.')
    return board
  }

  async function requireBoard(boardId: string): Promise<EditBoard> {
    const board = await readBoard(boardId)
    if (!board) throw new Error('This board no longer exists.')
    return board
  }

  async function readStack(boardId: string, stackId: string): Promise<EditStack | null> {
    ids(boardId, stackId)
    const value = await documents.read(stackFile(boardId, stackId))
    if (!value) return null
    const stack = stored.parseEditStack(value)
    if (stack.id !== stackId) throw new Error('Stack identity does not match its folder.')
    return stack
  }

  async function requireStack(boardId: string, stackId: string): Promise<EditStack> {
    const stack = await readStack(boardId, stackId)
    if (!stack) throw new Error('This picture is no longer on the board.')
    return stack
  }

  async function writeIndex(boardId: string, summaries: EditStackSummary[], rebuild = false) {
    const index: EditIndex = { schemaVersion: 1, kind: 'edit-index', boardId, stacks: summaries }
    // Reconstructing this derived cache does not admit new asset data.
    await documents.write(indexFile(boardId), index, rebuild ? desktopBootstrap.storage.documentReadBytes : MAX_INDEX_BYTES)
  }

  async function stackIds(boardId: string): Promise<string[]> {
    const found: string[] = []
    const pattern = new RegExp(`^${EDIT_BOARDS}/${boardId}/stacks/([^/]+)/stack\\.json$`)
    for (const file of await files().list(`${EDIT_BOARDS}/${boardId}/stacks`)) {
      const match = pattern.exec(file.path)
      if (match && v.is(editIdSchema, match[1])) found.push(match[1])
    }
    return found
  }

  /** The gallery catalog; rebuilt from the stack files when it is missing or unreadable. Runs inside the queue when it rebuilds. */
  async function readIndex(boardId: string): Promise<EditStackSummary[]> {
    try {
      const value = await documents.read(indexFile(boardId))
      if (value) return stored.parseEditIndex(value).stacks
    } catch {
      // fall through to a rebuild
    }
    const summaries: EditStackSummary[] = []
    for (const id of await stackIds(boardId)) {
      const stack = await readStack(boardId, id).catch(() => null)
      if (stack) summaries.push(stacks.summarize(stack))
    }
    summaries.sort(newestFirst)
    if (await readBoard(boardId)) await writeIndex(boardId, summaries, true)
    return summaries
  }

  /** The catalog without the queue; only an index that has to be rebuilt waits for it. */
  async function indexOf(boardId: string): Promise<EditStackSummary[]> {
    ids(boardId)
    const quick = await documents.read(indexFile(boardId)).then((value) => value ? stored.parseEditIndex(value).stacks : null, () => null)
    return quick ?? await files().serial(() => readIndex(boardId))
  }

  /** Saves a stack and its line in the board's index. */
  async function saveStack(boardId: string, stack: EditStack, bytes = MAX_DOCUMENT_BYTES) {
    const previous = await readStack(boardId, stack.id).catch(() => null)
    validateAssetChange(validation.stackSchema, stack, previous ?? undefined)
    await documents.write(stackFile(boardId, stack.id), stack, bytes)
    const summary = stacks.summarize(stack)
    const current = await readIndex(boardId)
    const next = current.some((item) => item.id === stack.id) ? current.map((item) => item.id === stack.id ? summary : item) : [...current, summary].sort(newestFirst)
    await writeIndex(boardId, next)
    return stack
  }

  async function removeVersionFiles(boardId: string, stackId: string, versionIds: readonly string[]) {
    for (const id of versionIds) {
      await files().remove(versionImage(boardId, stackId, id))
      await files().remove(versionThumb(boardId, stackId, id))
    }
  }

  async function readImageFile(boardId: string, stackId: string, versionId: string): Promise<Uint8Array | null> {
    ids(boardId, stackId, versionId)
    const bytes = await files().readBytes(versionImage(boardId, stackId, versionId), desktopBootstrap.storage.binaryReadBytes)
    if (bytes && !isCompletePng(bytes)) throw new Error('The image is damaged or was changed outside AIStudio.')
    return bytes
  }

  const requireRoom = async (boardId: string) => {
    if ((await readIndex(boardId)).length >= policies.edit.stacksMax) throw new Error(`A board holds at most ${policies.edit.stacksMax} pictures. Delete some first.`)
  }

  function checkPng(png: Uint8Array, maxBytes: number) {
    if (!isCompletePng(png)) throw new Error('The file is not a valid PNG image.')
    if (png.byteLength > maxBytes) throw new Error(`The picture is larger than the ${Math.floor(maxBytes / 1_000_000)} MB limit.`)
    const size = pngSize(png)
    if (!(size.width > 0 && size.height > 0)) throw new Error('The picture has no size.')
    return size
  }

  const update = (boardId: string, change: (stack: EditStack) => EditStack, stackId: string) =>
    files().serial(async () => saveStack(boardId, change(await requireStack(boardId, stackId))))

  async function complete(boardId: string, stackId: string, versionId: string, png: Uint8Array, recorded: RunParameters) {
    if (!isCompletePng(png)) throw new Error('ComfyUI returned an invalid PNG.')
    const stack = await requireStack(boardId, stackId)
    const size = checkPng(png, MAX_RESULT_BYTES)
    const finished = stacks.markComplete(stack, versionId, { ...size, bytes: png.byteLength }, recorded)
    await files().writeBytes(versionImage(boardId, stackId, versionId), png, 'image/png', MAX_RESULT_BYTES)
    const { stack: next, removed } = stacks.applyThen(finished, versionId)
    const saved = await saveStack(boardId, next)
    await removeVersionFiles(boardId, stackId, removed)
    return saved
  }

  return {
    boards: async (): Promise<EditBoardSummary[]> => {
      const found = new Set<string>()
      for (const file of await files().list(EDIT_BOARDS)) {
        const match = new RegExp(`^${EDIT_BOARDS}/([^/]+)/board\\.json$`).exec(file.path)
        if (match && v.is(editIdSchema, match[1])) found.add(match[1])
      }
      const out: EditBoardSummary[] = []
      for (const id of found) {
        const board = await readBoard(id).catch(() => null)
        if (!board) continue
        const index = await indexOf(id).catch(() => [] as EditStackSummary[])
        out.push({
          id, name: board.name, description: board.description, stacks: index.length,
          queued: index.reduce((sum, item) => sum + item.queued, 0), createdAt: board.createdAt, updatedAt: board.updatedAt,
        })
      }
      return out.sort((a, b) => a.id < b.id ? 1 : -1)
    },
    board: (boardId: string) => readBoard(boardId),
    createBoard: (input: { name: string; description?: string }) => files().serial(async (): Promise<EditBoard> => {
      const now = Date.now()
      const board: EditBoard = {
        schemaVersion: 1, kind: 'edit-board', id: uuidv7(now), name: v.parse(validation.nameSchema, input.name),
        description: input.description ?? '', setup: { model: '', loras: [] }, createdAt: now, updatedAt: now,
      }
      v.parse(validation.boardSchema, board)
      await documents.write(boardFile(board.id), board, MAX_DOCUMENT_BYTES)
      await writeIndex(board.id, [])
      return board
    }),
    updateBoard: (boardId: string, patch: { name?: string; description?: string; setup?: EditSetup }) => files().serial(async (): Promise<EditBoard> => {
      const board = await requireBoard(boardId)
      const next: EditBoard = {
        ...board,
        ...(patch.name !== undefined ? { name: patch.name } : {}),
        ...(patch.description !== undefined ? { description: patch.description } : {}),
        ...(patch.setup !== undefined ? { setup: patch.setup } : {}),
        updatedAt: Date.now(),
      }
      validateAssetChange(validation.boardSchema, next, board)
      await documents.write(boardFile(boardId), next, MAX_DOCUMENT_BYTES)
      return next
    }),
    deleteBoard: (boardId: string) => files().serial(async () => {
      ids(boardId)
      await files().remove(boardFolder(boardId), true)
    }),

    stacks: async (boardId: string) => {
      await requireBoard(boardId)
      return indexOf(boardId)
    },
    stack: (boardId: string, stackId: string) => readStack(boardId, stackId),
    importImage: (boardId: string, input: EditImport) => files().serial(async (): Promise<EditStack> => {
      await requireBoard(boardId)
      const size = checkPng(input.png, MAX_IMPORT_BYTES)
      const name = clip(v.parse(validation.nameSchema, input.name), nameChars)
      const origin = validation.parseEditOrigin(input.origin)
      const thumb = input.thumb && input.thumb.byteLength ? input.thumb : null
      if (thumb && (thumb.byteLength > MAX_IMPORT_BYTES || !JPEG_SIGNATURE.every((value, index) => thumb[index] === value))) throw new Error('The thumbnail is not a JPEG image.')
      await requireRoom(boardId)
      const stack = stacks.newStack({ id: uuidv7(), versionId: uuidv7(), name, origin, image: { ...size, bytes: input.png.byteLength }, picture: input.picture })
      try {
        await files().writeBytes(versionImage(boardId, stack.id, stack.original), input.png, 'image/png', MAX_IMPORT_BYTES)
        if (thumb) await files().writeBytes(versionThumb(boardId, stack.id, stack.original), thumb, 'image/jpeg', MAX_IMPORT_BYTES)
        const saved = await saveStack(boardId, stack)
        // Read in the background; the import is not held up by it. A copy brings its vision record along and is not read again.
        if (!input.picture?.vision) queueVision([{ store: source, path: versionImage(boardId, stack.id, stack.original), bytes: input.png }])
        return saved
      } catch (error) {
        await files().remove(stackFolder(boardId, stack.id), true).catch(() => {})
        throw error
      }
    }),
    renameStack: (boardId: string, stackId: string, name: string) => update(boardId, (stack) => ({ ...stack, name: v.parse(validation.nameSchema, name), updatedAt: Date.now() }), stackId),
    deleteStacks: (boardId: string, stackIdList: readonly string[]) => files().serial(async () => {
      ids(boardId)
      let removed = 0
      for (const id of new Set(stackIdList)) {
        ids(boardId, id)
        if (await files().remove(stackFolder(boardId, id), true)) removed++
      }
      if (removed && await readBoard(boardId)) {
        const gone = new Set(stackIdList)
        await writeIndex(boardId, (await readIndex(boardId)).filter((item) => !gone.has(item.id)))
      }
      return removed
    }),

    addVersions: (boardId: string, work: readonly (EditWork & { id: string })[]) => files().serial(async (): Promise<EditVersion[]> => {
      await requireBoard(boardId)
      const now = Date.now()
      const byStack = new Map<string, EditStack>()
      const made = new Map<string, EditVersion>()
      const gone: { stackId: string; ids: string[] }[] = []
      for (const item of work) {
        ids(boardId, item.stackId, item.id)
        const request = validation.parseEditRequest(item.request)
        let stack = byStack.get(item.stackId) ?? await requireStack(boardId, item.stackId)
        if (stacks.findVersion(stack, item.from)?.improved) throw new Error(stacks.IMPROVED_EDIT)
        const then = item.then ?? 'none'
        if (request.operation === 'enhance' && then === 'pick') throw new Error('An improved version is an output, not a version to work from: use "none", "original" or "replace" for an enhancement.')
        // an enhancement that stays as it is an improved version, kept apart; any other work changes the picture and drops them
        const improved = request.operation === 'enhance' && then === 'none'
        if (!improved) {
          const dropped = stacks.dropImproved(stack)
          if (dropped.removed.length) { stack = dropped.stack; gone.push({ stackId: item.stackId, ids: dropped.removed }) }
        }
        // where it comes from: the version it starts from, then the pictures its request reads (a reference, a control picture)
        const parent = stacks.requireVersion(stack, item.from)
        const reads = []
        for (const read of editRequestReads(request)) {
          const holder = read.stackId === item.stackId ? stack : byStack.get(read.stackId) ?? await readStack(boardId, read.stackId).catch(() => null)
          reads.push({ ...read, label: (holder && stacks.findVersion(holder, read.versionId)?.label) || 'Reference picture' })
        }
        const version: EditVersion = {
          id: item.id, parentId: item.from, operation: request.operation, status: 'queued',
          label: clip((item.label?.trim() || stacks.defaultLabel(request)), policies.validation.labelChars), request, then, improved,
          batch: item.batch ?? null, by: item.by, workflow: null, parameters: {}, image: null, error: null, createdAt: now, startedAt: null, finishedAt: null,
          picture: editRunPicture(boardId, item.stackId, parent, request, reads, now),
        }
        v.parse(validation.versionSchema, version)
        stack = stacks.addQueued(stack, [version], policies.edit.versionsMax)
        byStack.set(item.stackId, stack)
        made.set(item.id, version)
      }
      for (const stack of byStack.values()) await saveStack(boardId, stack)
      for (const item of gone) await removeVersionFiles(boardId, item.stackId, item.ids)
      return work.map((item) => made.get(item.id)!)
    }),
    startVersion: (boardId: string, stackId: string, versionId: string, planned: { workflow: string; parameters: RunParameters }) =>
      update(boardId, (stack) => stacks.markRunning(stack, versionId, planned), stackId),
    completeVersion: (boardId: string, stackId: string, versionId: string, png: Uint8Array, recorded: RunParameters) => files().serial(() => complete(boardId, stackId, versionId, png, recorded)),
    /** `completeVersion` for an image run: answers where the picture was saved (its store and path), for the vision step. */
    completeVersionSaved: (boardId: string, stackId: string, versionId: string, png: Uint8Array, recorded: RunParameters) => files().serial(async (): Promise<SavedImage> => {
      await complete(boardId, stackId, versionId, png, recorded)
      return { store: source, path: versionImage(boardId, stackId, versionId) }
    }),
    failVersion: (boardId: string, stackId: string, versionId: string, status: 'failed' | 'cancelled', error: string | null) => files().serial(async () => {
      const stack = await requireStack(boardId, stackId)
      const next = stacks.markFailed(stack, versionId, status, error === null ? null : clip(error, policies.validation.errorChars))
      return next === stack ? stack : saveStack(boardId, next)
    }),
    requeueVersion: (boardId: string, stackId: string, versionId: string) => update(boardId, (stack) => stacks.requeue(stack, versionId), stackId),

    pick: (boardId: string, stackId: string, versionId: string) => update(boardId, (stack) => stacks.pickVersion(stack, versionId), stackId),
    makeOriginal: (boardId: string, stackId: string, versionId: string, replace: boolean) => files().serial(async () => {
      const { stack, removed } = stacks.makeOriginal(await requireStack(boardId, stackId), versionId, replace)
      const saved = await saveStack(boardId, stack)
      await removeVersionFiles(boardId, stackId, removed)
      return saved
    }),
    discard: (boardId: string, stackId: string, versionIds: readonly string[]) => files().serial(async () => {
      const { stack, removed } = stacks.discardVersions(await requireStack(boardId, stackId), versionIds)
      if (!removed.length) return stack
      const saved = await saveStack(boardId, stack)
      await removeVersionFiles(boardId, stackId, removed)
      return saved
    }),
    prune: (boardId: string, stackId: string, keep: EditKeep, needed: ReadonlySet<string>) => files().serial(async () => {
      const before = await requireStack(boardId, stackId)
      const { stack, removed, left } = stacks.prune(before, keep, needed)
      if (!removed.length && stack.pick === before.pick) return { stack: before, removed: 0, left }
      const saved = await saveStack(boardId, stack)
      await removeVersionFiles(boardId, stackId, removed)
      return { stack: saved, removed: removed.length, left }
    }),
    split:(boardId: string, stackId: string, versionId: string) => files().serial(async (): Promise<EditStack> => {
      const source = await requireStack(boardId, stackId)
      const version = stacks.requireVersion(source, versionId)
      if (version.status !== 'complete' || !version.image) throw new Error('That version has no picture yet.')
      await requireRoom(boardId)
      const png = await readImageFile(boardId, stackId, versionId)
      if (!png) throw new Error('That version\'s picture is missing.')
      const thumb = await files().readBytes(versionThumb(boardId, stackId, versionId), desktopBootstrap.storage.binaryReadBytes)
      // the new stack's picture is a copy of the version's: what it knows comes along (vision included) with one more lineage step
      const known = editVersionMetadata(boardId, source, version)
      const stack = stacks.newStack({
        id: uuidv7(), versionId: uuidv7(), name: clip(version.operation === 'original' ? source.name : version.label, nameChars),
        origin: { by: 'split', stackId, versionId }, image: version.image, ...known ? { picture: copiedPicture(known, Date.now()) } : {},
      })
      try {
        await files().writeBytes(versionImage(boardId, stack.id, stack.original), png, 'image/png', MAX_RESULT_BYTES)
        if (thumb) await files().writeBytes(versionThumb(boardId, stack.id, stack.original), thumb, 'image/jpeg', MAX_IMPORT_BYTES)
        const saved = await saveStack(boardId, stack)
        if (!stack.versions[0]!.picture?.vision) queueVision([{ store: files().store, path: versionImage(boardId, stack.id, stack.original), bytes: png }])
        return saved
      } catch (error) {
        await files().remove(stackFolder(boardId, stack.id), true).catch(() => {})
        throw error
      }
    }),

    readImage: (boardId: string, stackId: string, versionId: string) => readImageFile(boardId, stackId, versionId),
    thumbnail: async (boardId: string, stackId: string, versionId: string, edge: number): Promise<{ bytes: Uint8Array; type: string } | null> => {
      ids(boardId, stackId, versionId)
      if (edge <= policies.edit.import.thumbEdge) {
        const own = await files().readBytes(versionThumb(boardId, stackId, versionId), desktopBootstrap.storage.binaryReadBytes)
        if (own) return { bytes: own, type: 'image/jpeg' }
      }
      const { edges, quality, cacheBytes } = policies.ui.gallery.thumbnails
      const size = edges.find((value) => value >= edge) ?? edges.at(-1)!
      const key = `${source.key}\n${source.incarnation ?? ''}\n${boardId}/${stackId}/${versionId}@${size}`
      return thumbnailCache.get(key, cacheBytes, () => readImageFile(boardId, stackId, versionId), (image) => thumbnail(image, size, quality) ?? { bytes: image, type: 'image/png' })
    },
    pending: async (boardId: string) => {
      const out: { stackId: string; version: EditVersion }[] = []
      for (const item of await indexOf(boardId)) {
        if (!item.queued) continue
        const stack = await readStack(boardId, item.id).catch(() => null)
        for (const version of stack?.versions ?? []) if (version.status === 'queued' || version.status === 'running') out.push({ stackId: item.id, version })
      }
      return out.sort((a, b) => a.version.createdAt - b.version.createdAt || (a.version.id < b.version.id ? -1 : 1))
    },
  }
}

type Bound = ReturnType<typeof createBoundEditStore>

/** Bound to whichever workspace is open (or, captured, to the one open when the work began) and one policy snapshot. */
export function createEditStore(source: FileStore | (() => FileStore) = activeFileStore, policies: () => Promise<AppPolicies> = readPolicies): EditStore {
  const workspace = () => typeof source === 'function' ? source() : source
  const call = <K extends keyof Bound>(name: K) =>
    (async (...args: unknown[]) => (createBoundEditStore(workspace(), await policies())[name] as (...values: unknown[]) => unknown)(...args)) as Bound[K]
  return {
    async capture(captured?: AppPolicies) {
      const snapshot = structuredClone(captured ?? await policies())
      return createEditStore(workspace(), async () => snapshot)
    },
    get key() { return workspace().key },
    boards: call('boards'), board: call('board'), createBoard: call('createBoard'), updateBoard: call('updateBoard'), deleteBoard: call('deleteBoard'),
    stacks: call('stacks'), stack: call('stack'), importImage: call('importImage'), renameStack: call('renameStack'), deleteStacks: call('deleteStacks'),
    addVersions: call('addVersions'), startVersion: call('startVersion'), completeVersion: call('completeVersion'), completeVersionSaved: call('completeVersionSaved'), failVersion: call('failVersion'),
    requeueVersion: call('requeueVersion'), pick: call('pick'), makeOriginal: call('makeOriginal'), discard: call('discard'), prune: call('prune'), split: call('split'),
    readImage: call('readImage'), thumbnail: call('thumbnail'), pending: call('pending'),
  }
}

export const editStore = createEditStore()

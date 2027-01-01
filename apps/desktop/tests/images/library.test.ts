import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { createImageSessionStore, type ImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { defaultStoredPicture } from '../../src/lib/pictures/carry.ts'
import { scopeView } from '../../src/plugins/image-edit/make/server/session-setup.ts'
import { SCRATCH_IMAGES } from '../../src/plugins/image-edit/make/contracts/storage.ts'
import type { SessionTask } from '../../src/plugins/image-edit/make/contracts/types.ts'
import { createDiskFileStore, createFiles, type FileStore } from '../../src/server/storage/file-store.ts'
import { testWorkspaceConfiguration } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function rejects(operation: () => unknown | Promise<unknown>, match?: string) {
  try { await operation() } catch (error) {
    if (match) assert(error instanceof Error && error.message.includes(match), String(error))
    return error
  }
  throw new Error('Expected operation to reject')
}

/** A temporary disk store behind a fresh image session store; removed afterwards. */
async function withStore(run: (store: ImageSessionStore, files: FileStore) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-library-test-'))
  try {
    const files = createDiskFileStore(join(root, 'store'))
    await run(createImageSessionStore(files, () => {}, testWorkspaceConfiguration), files)
  } finally { await rm(root, { recursive: true, force: true }) }
}

const uuid = () => crypto.randomUUID()

/** Smallest complete PNG (1×1), as base64. */
const PNG_BASE64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='
const png = () => Uint8Array.from(atob(PNG_BASE64), (c) => c.charCodeAt(0))

test('folders nest anywhere and a session sits in any folder or the root', () => withStore(async (store) => {
  const characters = await store.createFolder({ name: 'Characters' })
  const elves = await store.createFolder({ name: 'Elves', parent: characters.id })
  assert(elves.parent === characters.id, 'a folder nests in another')
  const ranger = await store.create({ name: 'Ranger', engine: 'sdxl', folder: elves.id, concept: 'elf ranger' })
  assert(ranger.folder === elves.id && ranger.config?.engine === 'sdxl', 'the session sits in the folder with its own engine')
  const other = await store.create({ name: 'Other', engine: 'qwen-image', folder: elves.id })
  assert(other.folder === elves.id, 'any engine shares a folder')

  await rejects(() => store.create({ name: 'Nowhere', folder: uuid() }), 'no longer exists')
  await rejects(() => store.createFolder({ name: 'Nowhere', parent: uuid() }), 'no longer exists')
  const moved = await store.moveSession(ranger.id, characters.id)
  assert(moved.folder === characters.id, 'a session moves into another folder')
  assert((await store.moveSession(ranger.id, null)).folder === null, 'and to the root')
  await rejects(() => store.moveSession(ranger.id, uuid()), 'no longer exists')
  assert((await store.get(ranger.id))!.folder === null, 'a refused move leaves the session where it was')
}))

test('deleting a folder moves its sessions and subfolders up to its parent and deletes nothing else', () => withStore(async (store) => {
  const top = await store.createFolder({ name: 'Characters' })
  const middle = await store.createFolder({ name: 'Elves', parent: top.id })
  const leaf = await store.createFolder({ name: 'Rangers', parent: middle.id })
  const inMiddle = await store.create({ name: 'Elf in the middle', folder: middle.id })
  const inLeaf = await store.create({ name: 'Ranger', folder: leaf.id })
  const atRoot = await store.create({ name: 'Loose' })

  const removed = await store.removeFolder(middle.id)
  assert(removed.movedSessions === 1 && removed.movedFolders === 1, JSON.stringify(removed))
  const library = await store.library()
  assert(!library.folders.some((folder) => folder.id === middle.id), 'the folder is gone')
  assert(library.folders.find((folder) => folder.id === leaf.id)?.parent === top.id, 'its subfolder moved up to its parent')
  assert((await store.get(inMiddle.id))!.folder === top.id, 'its session moved up to its parent')
  assert((await store.get(inLeaf.id))!.folder === leaf.id, 'a session deeper down stays where it was')
  assert(((await store.get(atRoot.id))!.folder ?? null) === null, 'a session at the root stays there')
  assert((await store.list()).length === 3, 'no session was deleted')

  await store.removeFolder(top.id)
  assert((await store.library()).folders.find((folder) => folder.id === leaf.id)?.parent === null, 'with no parent, subfolders move to the root')
  assert((await store.get(inMiddle.id))!.folder === null, 'and with no parent, sessions move to the root')
}))

test('a folder with its subtree moves into another folder or the root; loops are refused; a rename works', () => withStore(async (store) => {
  const outer = await store.createFolder({ name: 'Outer' })
  const inner = await store.createFolder({ name: 'Inner', parent: outer.id })
  const deep = await store.createFolder({ name: 'Deep', parent: inner.id })
  const apart = await store.createFolder({ name: 'Apart' })
  const session = await store.create({ name: 'Ranger', folder: deep.id })

  await rejects(() => store.updateFolder(outer.id, { parent: outer.id }), 'itself')
  await rejects(() => store.updateFolder(outer.id, { parent: deep.id }), 'inside it')
  await rejects(() => store.move({ kind: 'folder', id: outer.id }, { folder: deep.id }))
  await rejects(() => store.move({ kind: 'folder', id: outer.id }, { folder: outer.id }))
  await rejects(() => store.move({ kind: 'folder', id: outer.id }, { folder: uuid() }), 'no longer exists')

  const result = await store.move({ kind: 'folder', id: inner.id }, { folder: apart.id })
  assert(result.folders === 2 && result.sessions === 1, JSON.stringify(result))
  const library = await store.library()
  assert(library.folders.find((folder) => folder.id === inner.id)?.parent === apart.id, 'the folder moved into the other')
  assert(library.folders.find((folder) => folder.id === deep.id)?.parent === inner.id, 'its subtree came along')
  assert((await store.get(session.id))!.folder === deep.id, 'its session stays in its folder')

  await store.move({ kind: 'folder', id: inner.id }, { folder: null })
  assert((await store.library()).folders.find((folder) => folder.id === inner.id)?.parent === null, 'a folder moves to the root')
  const renamed = await store.updateFolder(inner.id, { name: 'Inner renamed', description: ' kept apart ' })
  assert(renamed.name === 'Inner renamed' && renamed.description === 'kept apart', JSON.stringify(renamed))
}))

test('a session moves into any folder or the root by move, and a busy session is refused', () => withStore(async (store) => {
  const folder = await store.createFolder({ name: 'Elves' })
  const session = await store.create({ name: 'Ranger', engine: 'sdxl' })
  const moved = await store.move({ kind: 'session', id: session.id }, { folder: folder.id })
  assert(moved.sessions === 1 && moved.folders === 0 && (await store.get(session.id))!.folder === folder.id, JSON.stringify(moved))
  await rejects(() => store.move({ kind: 'session', id: session.id }, { folder: null }, () => 'Ranger is working'), 'Ranger is working')
  assert((await store.get(session.id))!.folder === folder.id, 'a refused move moves nothing')
  await store.move({ kind: 'session', id: session.id }, { folder: null })
  assert(((await store.get(session.id))!.folder ?? null) === null, 'and it goes to the root')
  assert((await store.get(session.id))!.config?.engine === 'sdxl', 'its setup is untouched')
}))

test('a folder and a session each set their own setup, and the view shows the merged result with where each field came from', () => withStore(async (store) => {
  const folder = await store.createFolder({ name: 'Elves' })
  const session = await store.create({ name: 'Ranger', engine: 'sdxl', folder: folder.id })
  await store.setScopeConfig({ kind: 'folder', id: folder.id }, { engine: 'sdxl', model: 'sdxl/nova.safetensors', steps: 22, size: { width: 832, height: 1216 } })
  await store.setScopeConfig({ kind: 'session', id: session.id }, { engine: 'sdxl', loras: [{ kind: 'base', name: 'sdxl/ink.safetensors', strength: 0.6 }] })

  const view = await scopeView(store, { kind: 'session', id: session.id })
  assert(view.scope.label === 'Ranger', view.scope.label)
  assert(view.setup.engine === 'sdxl', view.setup.engine)
  assert(view.setup.chain.some((level) => level.kind === 'folder' && level.id === folder.id), JSON.stringify(view.setup.chain))
  assert(view.setup.effective.steps === 22 && view.setup.sources.steps?.kind === 'folder' && view.setup.sources.steps?.id === folder.id, 'the folder sets steps')
  assert(view.setup.effective.model === 'sdxl/nova.safetensors' && view.setup.sources.model?.kind === 'folder', 'the folder sets the model')
  assert(JSON.stringify(view.setup.effective.size) === JSON.stringify({ width: 832, height: 1216 }), 'the size comes from the folder')
  assert(view.setup.effective.loras.length === 1 && view.setup.own.loras?.length === 1 && view.setup.sources.loras === undefined, 'the session sets its own LoRA')
  assert(view.setup.own.steps === undefined && view.setup.own.model === undefined, 'the session keeps only what it sets itself')
  assert(view.setup.inherited.steps === 22 && view.setup.inherited.loras.length === 0, 'what the session would inherit ignores its own LoRA')

  const folderView = await scopeView(store, { kind: 'folder', id: folder.id })
  assert(folderView.scope.label === 'Elves' && folderView.setup.effective.steps === 22, 'a folder shows its own setup')
}))

test('rules add up from the folders down, a folder or session can hide an inherited rule, and restoring it brings it back', () => withStore(async (store) => {
  const outerRule = { id: uuid(), text: 'no text on the image' }
  const hiddenRule = { id: uuid(), text: 'sharp focus' }
  const folderRule = { id: uuid(), text: 'full body' }
  const ownRule = { id: uuid(), text: 'a longbow' }
  const outer = await store.createFolder({ name: 'Outer', rules: [outerRule, hiddenRule] })
  const folder = await store.createFolder({ name: 'Elves', parent: outer.id, rules: [folderRule] })
  const session = await store.create({ name: 'Ranger', folder: folder.id, rules: [ownRule] })

  const plain = await scopeView(store, { kind: 'session', id: session.id })
  assert(plain.rules.effective.map((rule) => rule.text).join('|') === 'a longbow|full body|no text on the image|sharp focus', JSON.stringify(plain.rules.effective))
  assert(plain.rules.effective[2].from?.kind === 'folder' && plain.rules.effective[0].from === null, 'each rule says where it comes from')

  await store.setScopeRules({ kind: 'session', id: session.id }, [ownRule], [hiddenRule.id])
  const hidden = await scopeView(store, { kind: 'session', id: session.id })
  assert(!hidden.rules.effective.some((rule) => rule.id === hiddenRule.id), 'the hidden rule no longer applies')
  assert(hidden.rules.inherited.find((rule) => rule.id === hiddenRule.id)?.hidden === true, 'it is still listed as inherited, and hidden')
  assert(JSON.stringify(hidden.rules.hidden) === JSON.stringify([hiddenRule.id]), 'the view names what the session hides')

  await store.setScopeRules({ kind: 'session', id: session.id }, [ownRule], [])
  const restored = await scopeView(store, { kind: 'session', id: session.id })
  assert(restored.rules.effective.some((rule) => rule.id === hiddenRule.id), 'restoring the rule brings it back')

  // a folder hides an outer folder's rule for everything inside it, not for the outer folder
  await store.setScopeRules({ kind: 'folder', id: folder.id }, [folderRule], [outerRule.id])
  const inFolder = await scopeView(store, { kind: 'session', id: session.id })
  assert(!inFolder.rules.effective.some((rule) => rule.id === outerRule.id), 'the folder hides the outer rule for its sessions')
  const outerView = await scopeView(store, { kind: 'folder', id: outer.id })
  assert(outerView.rules.effective.some((rule) => rule.id === outerRule.id), 'the outer folder keeps it')
  await rejects(() => store.setScopeRules({ kind: 'folder', id: uuid() }, [], []), 'no longer exists')
}))

test('an old session document with a pin reads with config.engine, and an update keeps it', () => withStore(async (store, files) => {
  const session = await store.create({ name: 'Made with a pin' })
  const path = `${SCRATCH_IMAGES}/${session.id}/session.json`
  const document = await createFiles(files).readJson(path, 1_000_000) as Record<string, unknown>
  document.pin = { engine: 'sdxl', preset: 'illustrious' }
  await createFiles(files).writeJson(path, document, 1_000_000)
  const legacy = (await store.get(session.id))!
  assert(legacy.config?.engine === 'sdxl' && !('pin' in legacy), JSON.stringify(legacy.config))
  assert((await store.list())[0].engine === 'sdxl', 'its summary carries the engine')
  const renamed = await store.update({ sessionId: session.id, expectedRevision: legacy.revision, name: 'Renamed' })
  assert(renamed.name === 'Renamed' && renamed.config?.engine === 'sdxl', 'an update keeps the engine')
}))

test('finishing a task clears it and keeps it as the last task, with its images still there', () => withStore(async (store) => {
  const session = await store.create({ name: 'Loop', engine: 'sdxl', concept: 'elf ranger' })
  const { imageId } = await store.addPicture(session.id, { png: png(), label: 'best', picture: defaultStoredPicture('derived') })
  const task: SessionTask = {
    kind: 'loop', count: 4, done: 2, goal: 'elf ranger', rate: true,
    best: { score: 7, image: imageId }, last: { score: 6, image: imageId }, stale: 1, setups: [], startedAt: Date.now(),
  }
  await store.setTask(session.id, task)
  assert((await store.get(session.id))!.task?.kind === 'loop', 'the task runs')
  await store.finishTask(session.id, task)
  const after = (await store.get(session.id))!
  assert(after.task === null, 'the running task is cleared')
  assert(after.lastTask?.kind === 'loop' && after.lastTask.done === 2 && after.lastTask.best?.image === imageId, JSON.stringify(after.lastTask))
}))

test('the session list carries each session\'s engine, folder and concept', () => withStore(async (store) => {
  const folder = await store.createFolder({ name: 'Elves' })
  const ranger = await store.create({ name: 'Ranger', engine: 'sdxl', folder: folder.id, concept: 'elf ranger character concepts' })
  const loose = await store.create({ name: 'Loose' })
  const summaries = await store.list()
  const inFolder = summaries.find((item) => item.id === ranger.id)
  const atRoot = summaries.find((item) => item.id === loose.id)
  assert(inFolder?.engine === 'sdxl' && inFolder.folder === folder.id && inFolder.concept === 'elf ranger character concepts', JSON.stringify(inFolder))
  assert(atRoot?.engine === null && atRoot.folder === null && atRoot.concept === '', JSON.stringify(atRoot))
}))

test('engines(sessionId) counts images per engine, and images(sessionId, { engines }) filters', () => withStore(async (store, files) => {
  const session = await store.create({ name: 'Mixed' })
  const stamp = async (engine: string | null, model: string) => {
    const { imageId } = await store.addPicture(session.id, { png: png(), label: `${engine ?? 'none'} ${model}`, picture: defaultStoredPicture('derived') })
    const dir = `${SCRATCH_IMAGES}/${session.id}`
    const meta = await createFiles(files).readJson(`${dir}/images/${imageId}/metadata.json`, 1_000_000) as Record<string, unknown>
    await createFiles(files).writeJson(`${dir}/images/${imageId}/metadata.json`, { ...meta, ...(engine ? { engine } : {}), parameters: { model } }, 1_000_000)
    const index = await createFiles(files).readJson(`${dir}/index.json`, 1_000_000) as { images: Record<string, unknown>[] }
    index.images = index.images.map((image) => image.id === imageId ? { ...image, ...(engine ? { engine } : {}), model } : image)
    await createFiles(files).writeJson(`${dir}/index.json`, index, 1_000_000)
    return imageId
  }
  const a = await stamp('sdxl', 'nova.safetensors')
  const b = await stamp('sdxl', 'nova.safetensors')
  const c = await stamp('qwen-image', 'qwen.safetensors')
  const d = await stamp(null, 'none')

  const engines = await store.engines(session.id)
  assert(JSON.stringify(engines) === JSON.stringify([{ engine: 'sdxl', count: 2 }, { engine: 'qwen-image', count: 1 }]), JSON.stringify(engines))
  const all = await store.images(session.id)
  assert(all.total === 4, 'no list shows all')
  assert((await store.images(session.id, { engines: [] })).total === 4, 'an empty list shows all')
  const sdxl = await store.images(session.id, { engines: ['sdxl'] })
  assert(sdxl.total === 2 && sdxl.images.every((image) => image.engine === 'sdxl' && image.model === 'nova.safetensors'), JSON.stringify(sdxl.images))
  const both = await store.images(session.id, { engines: ['sdxl', 'qwen-image'] })
  assert(both.total === 3 && !both.images.some((image) => image.id === d), 'an image with no engine is left out of a filter')
  const ids = await store.imageIds(session.id, { engines: ['qwen-image'] })
  assert(ids.length === 1 && ids[0] === c, JSON.stringify(ids))
  const located = await store.locate(session.id, a, { engines: ['qwen-image'] })
  assert(located.index === null && located.total === 1, 'an image outside the filter is not located')
  assert((await store.locate(session.id, b, { engines: ['sdxl'] })).index !== null, 'one inside it is')
}))

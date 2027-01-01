import { uuidv7 } from '~/lib/ids'
import type { JsonObject } from '~/lib/json'
import { desktopBootstrap } from '~/lib/policies/bootstrap'
import { appendJournal } from '~/server/journal'
import { processSingleton } from '~/server/process-singleton'
import { cleanStorePath, createFiles, type FileStore, type StoredFile } from '~/server/storage/file-store'
import { STAGES, type Character, type CharacterSummary, type StageId } from '../contracts/types'
import { parseCharacter, summarize } from '../domain/character'
import { isRunPath } from '../domain/files'

/**
 * Characters on disk, through the workspace's FileStore (the images area: the manifest's `characters/` root):
 * `characters/<id>/character.json` (the record), `characters/<id>/journal.jsonl` (what was done, in order) and every run's files in
 * `characters/<id>/<stage>/<runId>/`. Records are checked structurally on read; one that is not a character is left out of the list
 * and refused by `read` in words. Changes to one character go through its own queue (`update`), never the store's queue, so the
 * journal (which takes the store's queue) is always appended after the change is written, outside it.
 */

export const CHARACTERS_ROOT = 'characters'
const DOCUMENT_BYTES = desktopBootstrap.storage.documentReadBytes
/** The biggest file a run keeps: a detailed sculpt or skin. */
export const FILE_BYTES = 4 * 1024 ** 3
const ID = /^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/

export const isCharacterId = (value: string) => ID.test(value)
export const validId = (value: string, what = 'id') => {
  if (!ID.test(value)) throw new Error(`Invalid ${what}.`)
  return value
}
export const newId = () => uuidv7()

export const characterFolder = (id: string) => `${CHARACTERS_ROOT}/${validId(id)}`
export const characterFile = (id: string) => `${characterFolder(id)}/character.json`
export const journalFile = (id: string) => `${characterFolder(id)}/journal.jsonl`
export const runFolder = (id: string, stage: StageId, runId: string) => {
  if (!STAGES.includes(stage)) throw new Error('Invalid stage.')
  return `${characterFolder(id)}/${stage}/${validId(runId, 'run')}`
}
/** A file of a run; a path that leaves the run's folder is refused. */
export function runFilePath(id: string, stage: StageId, runId: string, path: string): string {
  if (!isRunPath(path)) throw new Error('Invalid file name.')
  return cleanStorePath(`${runFolder(id, stage, runId)}/${path}`)
}

export class CharacterMissingError extends Error {
  constructor() {
    super('This character no longer exists.')
    this.name = 'CharacterMissingError'
  }
}

/** One queue per character (process-wide, so a hot reload keeps the order). */
const queues = processSingleton('characters.queues', () => new Map<string, Promise<unknown>>())

function serial<T>(key: string, operation: () => Promise<T>): Promise<T> {
  const previous = queues.get(key) ?? Promise.resolve()
  const pending = previous.catch(() => {}).then(operation)
  queues.set(key, pending)
  void pending.finally(() => { if (queues.get(key) === pending) queues.delete(key) }).catch(() => {})
  return pending
}

export type JournalNote = { by: 'user' | 'agent' | 'system'; action: string; target?: string | null; args?: JsonObject; result?: string | null }

export type CharactersStore = ReturnType<typeof createCharactersStore>

export function createCharactersStore(source: FileStore) {
  const files = createFiles(source)

  async function read(id: string): Promise<Character | null> {
    const value = await files.readJson(characterFile(id), DOCUMENT_BYTES)
    if (value === null) return null
    const parsed = parseCharacter(value)
    if (!parsed.ok) throw new Error(`This character's record cannot be read: ${parsed.reason}.`)
    if (parsed.character.id !== id) throw new Error('This character\'s record names another character.')
    return parsed.character
  }

  return {
    key: source.key,
    source,

    async list(): Promise<CharacterSummary[]> {
      const found = (await files.list(`${CHARACTERS_ROOT}/`)).filter((file) => /^characters\/[^/]+\/character\.json$/.test(file.path))
      const read = await Promise.all(found.map(async (file) => {
        try {
          const parsed = parseCharacter(await files.readJson(file.path, DOCUMENT_BYTES))
          return parsed.ok ? parsed.character : null
        } catch {
          return null
        }
      }))
      return read.filter((character): character is Character => character !== null).map(summarize).sort((a, b) => b.updatedAt - a.updatedAt)
    },

    read,

    async get(id: string): Promise<Character> {
      const character = await read(id)
      if (!character) throw new CharacterMissingError()
      return character
    },

    create(character: Character): Promise<Character> {
      return serial(`${source.key}\n${character.id}`, async () => {
        if (await read(character.id).catch(() => null)) throw new Error('A character with this id exists.')
        await files.writeJson(characterFile(character.id), character, DOCUMENT_BYTES)
        return character
      })
    },

    /** One read-modify-write in the character's queue. `apply` returning the same object writes nothing. */
    update(id: string, apply: (character: Character) => Character, now = Date.now()): Promise<Character> {
      return serial(`${source.key}\n${id}`, async () => {
        const current = await read(id)
        if (!current) throw new CharacterMissingError()
        const next = apply(current)
        if (next === current) return current
        const saved = { ...next, id, updatedAt: now }
        await files.writeJson(characterFile(id), saved, DOCUMENT_BYTES)
        return saved
      })
    },

    /** Deletes the character's folder (its runs' files too). */
    remove(id: string): Promise<number> {
      return serial(`${source.key}\n${id}`, () => files.remove(characterFolder(id), true))
    },

    async journal(id: string, note: JournalNote, at = Date.now()) {
      await appendJournal(files, journalFile(id), {
        at, by: note.by, turn: null, area: 'characters', action: note.action, target: note.target ?? null, args: note.args ?? {}, result: note.result ?? null,
      })
    },

    async writeRunFile(id: string, stage: StageId, runId: string, path: string, bytes: Uint8Array, type: string) {
      await files.writeBytes(runFilePath(id, stage, runId, path), bytes, type, FILE_BYTES)
    },
    readRunFile: (id: string, stage: StageId, runId: string, path: string) => files.readBytes(runFilePath(id, stage, runId, path), FILE_BYTES),
    removeRunFolder: (id: string, stage: StageId, runId: string) => files.remove(runFolder(id, stage, runId), true),
    removeRunPath: (id: string, stage: StageId, runId: string, path: string) => files.remove(runFilePath(id, stage, runId, path), true),

    async stat(path: string): Promise<StoredFile | null> {
      if (source.stat) return await source.stat(path)
      return (await source.list(path)).find((file) => file.path === path) ?? null
    },
    async open(path: string, range?: { start: number; end?: number }): Promise<ReadableStream<Uint8Array> | null> {
      if (source.openRead) return await source.openRead(path, range)
      const bytes = await source.read(path, FILE_BYTES)
      if (!bytes) return null
      const part = range ? bytes.subarray(range.start, range.end === undefined ? undefined : range.end + 1) : bytes
      return new ReadableStream({ start(controller) { controller.enqueue(part); controller.close() } })
    },
  }
}

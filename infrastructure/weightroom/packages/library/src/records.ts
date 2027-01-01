import { readdir } from 'node:fs/promises'
import { join } from 'node:path'
import type { ModelRecord } from '../../core/mod.ts'
import { readJson, removeQuiet, writeJsonAtomic } from './atomic.ts'
import { LAYOUT, recordPath } from './paths.ts'

export async function readRecord(home: string, id: string): Promise<ModelRecord | null> {
  return await readJson<ModelRecord>(recordPath(home, id))
}

export async function writeRecord(home: string, record: ModelRecord): Promise<void> {
  await writeJsonAtomic(recordPath(home, record.id), record)
}

export async function removeRecord(home: string, id: string): Promise<void> {
  await removeQuiet(recordPath(home, id))
}

/** All record ids present under `records/`. */
export async function listRecordIds(home: string): Promise<string[]> {
  const dir = join(home, LAYOUT.records)
  const ids: string[] = []
  try {
    for (const entry of await readdir(dir, { withFileTypes: true })) {
      if (entry.isFile() && entry.name.endsWith('.json')) ids.push(entry.name.slice(0, -'.json'.length))
    }
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code !== 'ENOENT') throw err
  }
  return ids
}

export async function readAllRecords(home: string): Promise<ModelRecord[]> {
  const ids = await listRecordIds(home)
  const records: ModelRecord[] = []
  for (const id of ids) {
    const record = await readRecord(home, id)
    if (record) records.push(record)
  }
  return records
}

import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { ModelRecord } from '../../core/mod.ts'

export function makeRecord(partial: Partial<ModelRecord> & { id: string }): ModelRecord {
  const now = new Date().toISOString()
  const base: ModelRecord = {
    schema: 1,
    id: partial.id,
    name: 'Test Model',
    source: { type: 'url', url: 'file:///test/model.safetensors' },
    files: [
      {
        path: `store/${partial.id}/model.safetensors`,
        name: 'model.safetensors',
        size: 1234,
        sha256: null,
        role: 'model',
        format: 'safetensors',
      },
    ],
    classification: {
      kind: 'lora',
      family: 'illustrious',
      format: 'safetensors',
      precision: null,
      confidence: 0.9,
      claims: [],
      conflicts: [],
    },
    overrides: {},
    triggerWords: [],
    tags: [],
    media: [],
    nsfw: false,
    links: [{ view: 'comfyui', folder: 'loras', name: 'illustrious/model.safetensors' }],
    origin: { via: 'download', at: now },
    createdAt: now,
    updatedAt: now,
  }
  return { ...base, ...partial }
}

export async function seedRecord(home: string, record: ModelRecord): Promise<void> {
  await mkdir(join(home, 'records'), { recursive: true })
  await writeFile(join(home, 'records', `${record.id}.json`), JSON.stringify(record, null, 2), 'utf8')
}

/** Writes a file under `store/<id>/…`, matching where a record's RecordFile.path points. */
export async function seedStoreFile(home: string, relPathUnderHome: string, content: Uint8Array): Promise<void> {
  const full = join(home, relPathUnderHome)
  await mkdir(join(full, '..'), { recursive: true })
  await writeFile(full, content)
}

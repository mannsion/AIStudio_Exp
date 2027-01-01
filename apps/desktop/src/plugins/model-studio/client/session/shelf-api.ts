import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import { resources } from '~/lib/events/resources'
import { FORGE_ENGINE } from '~/plugins/model-studio/domain/library'

/** A LoRA the session can use: installed for Qwen-Image, with its hash (the id a rack keeps it by) and whether it was forged here. */
export type ShelfLora = { lora: string; sha256: string; name: string; triggers: string[]; tags: string[]; forged: boolean }

const hashes = new Map<string, { sha256: string; forged: boolean }>()
const CHUNK = 8

/** The installed Qwen-Image LoRAs of the image catalog (weightroom), each with its sha256 and origin, read once per record. */
export const listForgeShelf = createServerFn({ method: 'GET' }).handler(async (): Promise<ShelfLora[]> => {
  const [{ imageModelCatalog }, { weightroom }] = await Promise.all([import('~/server/image-inference/catalog'), import('~/server/weightroom/client')])
  const catalog = await imageModelCatalog(FORGE_ENGINE)
  const client = weightroom()
  const shelf: ShelfLora[] = []
  for (let from = 0; from < catalog.loras.length; from += CHUNK) {
    const part = catalog.loras.slice(from, from + CHUNK)
    await Promise.all(part.map(async (option) => {
      let known = hashes.get(option.id)
      if (!known) {
        const record = (await client.model(option.id).catch(() => null))?.record
        if (!record) known = { sha256: '', forged: false }
        else {
          const origin = record.origin as { via?: string } | undefined
          known = { sha256: record.files.find((file) => file.role === 'model' && file.sha256)?.sha256 ?? '', forged: origin?.via === 'forge' }
          hashes.set(option.id, known)
        }
      }
      shelf.push({ lora: option.name, sha256: known.sha256, name: option.title, triggers: option.triggerWords, tags: option.tags ?? [], forged: known.forged })
    }))
  }
  return shelf.sort((a, b) => a.name.localeCompare(b.name))
})

export const forgeShelfQuery = queryOptions({ queryKey: ['forge-shelf'], queryFn: () => listForgeShelf(), meta: { reads: [resources.weightroomModels] } })

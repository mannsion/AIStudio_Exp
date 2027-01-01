import type { DiskUseProvider } from '~/server/disk-use/provider'
import { publish } from '~/server/events/bus'
import { CHARACTERS_CHANGED, STAGES } from '../contracts/types'
import { charactersRunner } from './service'
import { characterFolder, createCharactersStore, validId } from './store'

/**
 * What Settings › Disk use sees of Characters: each character with its folder and a status read from its stages: working now
 * (a stage running or queued), finished (its rig is made: it can be exported) or not finished. There is no stored "abandoned"
 * mark; a character that is not finished and not working is the one the owner may have given up on. Removing one is the
 * plugin's own delete: its work stops, its folder goes, the runner forgets it.
 */
export const charactersDiskUse: DiskUseProvider = {
  prefix: 'characters/',
  area: 'images',
  noun: 'character',
  async list(store) {
    return (await createCharactersStore(store).list()).map((summary) => ({
      id: summary.id,
      name: summary.name,
      folder: characterFolder(summary.id),
      status: STAGES.some((stage) => summary.stages[stage] === 'running' || summary.stages[stage] === 'queued') ? 'in-progress' as const
        : summary.stages.rig === 'done' ? 'finished' as const : 'unfinished' as const,
    }))
  },
  async remove(store, id) {
    const characters = createCharactersStore(store)
    validId(id)
    await charactersRunner.stop(characters.key, id)
    await characters.remove(id)
    charactersRunner.forget(characters.key, id)
    if (characters.key.startsWith('workspace:')) publish(characters.key as `workspace:${string}`, CHARACTERS_CHANGED, { characterId: id, removed: true })
  },
}

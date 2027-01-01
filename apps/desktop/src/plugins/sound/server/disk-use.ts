import type { DiskUseProvider } from '~/server/disk-use/provider'
import { SOUND_ROOT, soundSessionDir } from '../contracts/storage'
import { soundRunner } from './runner'
import { assertSoundId, createSoundStore } from './store'

/** What Settings › Disk use sees of Sound: every Make session folder, with its live status and safe deletion. */
export const soundDiskUse: DiskUseProvider = {
  prefix: SOUND_ROOT,
  area: 'videos',
  noun: 'session',
  async list(store) {
    const sessions = await createSoundStore(store).listSessions()
    return sessions.map((session) => {
      const live = soundRunner.live(store.key, session.id)
      return {
        id: session.id,
        name: session.name,
        folder: soundSessionDir(session.id),
        status: live?.running
          ? 'in-progress' as const
          : session.keptCount > 0
            ? 'finished' as const
            : 'unfinished' as const,
      }
    })
  },
  async remove(store, id) {
    assertSoundId(id, 'session')
    soundRunner.cancel(store.key, id)
    await createSoundStore(store).deleteSession(id)
  },
}

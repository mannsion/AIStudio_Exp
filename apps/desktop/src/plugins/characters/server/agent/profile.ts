import { engineRegistry } from '~/lib/engines'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import { agentFocus } from '~/server/agents/focus'
import { readSubjectOverrides, writeSubjectOverrides } from '~/server/agents/subjects'
import { LIBRARY_SUBJECT } from '../../contracts/targets'
import { isBusy, withLive } from '../../domain/view'
import { frontOf, recentCharacter } from './front'
import { libraryValues } from './words'

/** The Characters service, loaded on use (it pulls in the runner and its stages). */
export const charactersService = async () => (await import('../service')).charactersService

/**
 * Bit in Characters (agent doc profiles/characters): one agent for the whole plugin. He sees the workspace's characters with how far each is,
 * what works now anywhere, the image engines the design can be drawn on, where the user is (the page's agent focus) and, for the
 * character in front, its brief, its ten stages with their picked runs' key numbers and the checks that missed, what runs and what is
 * out of date, all read from the same service the studio reads.
 */
export const charactersAgent: AgentProfileAdapter = {
  // the session's own changes (`/sysprompt`, `/tools`, rewritten sections), kept in the library's conversation document
  sessionOverrides: (services, subjectId) => readSubjectOverrides(services, LIBRARY_SUBJECT, subjectId),
  saveSessionOverrides: (services, subjectId, next) => writeSubjectOverrides(services, LIBRARY_SUBJECT, subjectId, next),
  values: async (subject, services) => {
    const service = await charactersService()
    const [list, docs] = await Promise.all([service.list(), services.docs()])
    const focus = agentFocus(LIBRARY_SUBJECT, subject.id)
    const at = frontOf(list, focus, recentCharacter.get(subject.id))
    const working = list.filter((item) => isBusy(item.stages))
    const lives = await Promise.all(working.map(async (item) => ({ name: item.name, id: item.id, live: await service.live(item.id) })))
    const frontLive = at ? lives.find((item) => item.id === at.id)?.live ?? await service.live(at.id) : null
    const front = at && frontLive ? { character: withLive(await service.get(at.id), frontLive), live: frontLive, open: at.open } : null
    return libraryValues({ list, engines: engineRegistry(docs.catalog).image, front, busy: lives, focus })
  },
}

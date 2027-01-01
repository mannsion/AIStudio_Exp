import { makeBackend } from '../context'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import { readSubjectOverrides, writeSubjectOverrides } from '~/server/agents/subjects'
import type { ImageModelCatalog } from '~/lib/image-inference/catalog'
import { enginePrompting } from '~/lib/image-inference/prompting'
import { engineRegistry } from '~/lib/engines'
import { flattenLoras } from '~/lib/image-inference/loras'
import { refineChoiceText } from '~/lib/image-inference/refine'
import { faceChoiceText } from '~/lib/image-inference/face'
import { childFolders } from '~/plugins/image-edit/make/domain/scopes'
import type { ImageSessionSummary, ScopeConfig, SessionRule } from '~/plugins/image-edit/make/contracts/types'

const fileName = (name: string) => name.split('/').pop() ?? name

/** The first sentence of a text, flattened to one line. */
function firstSentence(text: string): string {
  const flat = text.replace(/\s+/g, ' ').trim()
  const end = flat.search(/[.!?](\s|$)/)
  return end >= 0 ? flat.slice(0, end + 1) : flat
}

const STYLE_WORDS = { tags: 'tags', phrases: 'short phrases', prose: 'a prose paragraph' } as const

/** A setup as words: the parts a config sets (an own config lists what it sets; an effective one lists all of it). */
export function setupText(config: ScopeConfig): string {
  const parts: string[] = []
  if (config.engine !== undefined) parts.push(`engine ${config.engine}`)
  if (config.model !== undefined) parts.push(config.model ? `model ${fileName(config.model)}` : 'the engine\'s default model')
  if (config.loras !== undefined) parts.push(config.loras.length ? `LoRAs ${flattenLoras(config.loras).map((entry) => `${fileName(entry.name)}@${entry.strength}`).join(', ')}` : 'no LoRAs')
  if (config.steps !== undefined) parts.push(config.steps === null ? 'the preset\'s steps' : `${config.steps} steps`)
  if (config.refine !== undefined) parts.push(refineChoiceText(config.refine))
  if (config.face !== undefined) parts.push(faceChoiceText(config.face))
  if (config.size !== undefined) parts.push(config.size ? `${config.size.width}×${config.size.height}` : 'auto size')
  return parts.join(', ') || 'none of its own'
}

const rulesText = (rules: readonly SessionRule[]) => rules.length ? rules.map((rule) => rule.text).join(' | ') : 'none'

/** One session as the library lists it: its id, name, concept and image count. */
const sessionItem = (session: ImageSessionSummary, indent: string) => `${indent}- session ${session.id} "${session.name}" · concept: ${session.concept || 'none'} · ${session.imageCount} images`

/** The sessions agent: sees the engines, the folder tree and every session, and organizes them (agent doc profiles/image-sessions). */
export const imageSessionsAgent: AgentProfileAdapter = {
  // the sessions agent's own changes (`/sysprompt`, `/tools`, rewritten sections), kept in its conversation document
  sessionOverrides: (services, subjectId) => readSubjectOverrides(services, 'image-library', subjectId),
  saveSessionOverrides: (services, subjectId, next) => writeSubjectOverrides(services, 'image-library', subjectId, next),
  values: async (_subject, services) => {
    const images = makeBackend(services).images
    const prompting = (await services.docs()).prompting
    const engines = engineRegistry((await services.docs()).catalog).image
    const library = await images.library()
    const sessions = await images.list()

    // one catalog per engine; an unreadable one reads as "models unknown" rather than failing the turn
    const catalogs = new Map<string, Promise<ImageModelCatalog | null>>()
    const catalogOf = (engine: string) => {
      let found = catalogs.get(engine)
      if (!found) {
        found = (async () => {
          try {
            const catalog = await services.imageCatalog?.(engine)
            return catalog && !catalog.error ? catalog : null
          } catch {
            return null
          }
        })()
        catalogs.set(engine, found)
      }
      return found
    }

    const engineItems: string[] = []
    for (const engine of engines) {
      const catalog = await catalogOf(engine.id)
      const models = catalog ? `${catalog.models.length} models installed` : 'models unknown'
      const text = enginePrompting(prompting, engine.id)
      const about = firstSentence(text.description)
      engineItems.push(`- ${engine.id} · ${engine.label} (${engine.short})${about ? `: ${about}` : ''}; prompts: ${STYLE_WORDS[text.presets[0]?.style ?? 'prose']}; ${models}`)
    }

    // the folders (each with what is inside it) first, then the sessions directly in the level; a session whose folder is gone sits at the root
    const known = new Set(library.folders.map((folder) => folder.id))
    const levelItems = (parent: string | null, indent: string): string[] => [
      ...childFolders(library, parent).flatMap((folder) => [
        `${indent}- folder ${folder.id} "${folder.name}"${folder.description ? `: ${folder.description}` : ''}; rules: ${rulesText(folder.rules)}; setup: ${setupText(folder.config)}`,
        ...levelItems(folder.id, `${indent}  `),
      ]),
      ...sessions.filter((session) => (session.folder && known.has(session.folder) ? session.folder : null) === parent).map((session) => sessionItem(session, indent)),
    ]
    const libraryItems = levelItems(null, '')

    const folderName = (session: ImageSessionSummary) => library.folders.find((folder) => folder.id === session.folder)?.name ?? 'root'
    const sessionList = sessions.map((session) => `- ${session.id} "${session.name}" · engine: ${session.engine ?? 'workspace default'} · folder: ${folderName(session)} · concept: ${session.concept || 'none'} · ${session.imageCount} images${session.tags.length ? ` · tags: ${session.tags.join(', ')}` : ''}${session.running ? ' · making an image now' : ''}`)

    return {
      engines: engineItems.length ? engineItems.join('\n') : null,
      library: libraryItems.length ? libraryItems.join('\n') : null,
      session_count: String(sessions.length),
      folder_count: String(library.folders.length),
      sessions: sessionList.length ? sessionList.join('\n') : null,
    }
  },
}

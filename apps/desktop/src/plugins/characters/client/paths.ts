import { STAGES, type StageId } from '../contracts/types'

/** The plugin's pages: the home `/characters` and one character's studio `/characters/<id>` (`?stage=` opens it on a stage). */
export const CHARACTERS_HOME = '/characters'
export const characterPage = (id: string) => `${CHARACTERS_HOME}/${encodeURIComponent(id)}`

/** The character a path shows, or null. */
export function characterIdOf(pathname: string): string | null {
  const match = /^\/characters\/([^/?]+)\/?$/.exec(pathname)
  return match ? decodeURIComponent(match[1]!) : null
}

/** The stage a query string asks for, or null. */
export function stageOfSearch(search: string): StageId | null {
  const value = new URLSearchParams(search).get('stage')
  return (STAGES as readonly string[]).includes(value ?? '') ? value as StageId : null
}

/**
 * Remembered view choices (plugin state). The selected stage is remembered per character rather than kept in the address, so
 * choosing a stage never opens another tab.
 */
export const remembered = {
  stage: (id: string) => `stage:${id}`,
  run: (id: string, stage: StageId) => `run:${id}:${stage}`,
  params: (id: string, stage: StageId) => `params:${id}:${stage}`,
  rail: 'studio.rail',
  activity: 'studio.activity',
  activityOpen: 'studio.activity.open',
  inspectorTab: 'studio.inspector.tab',
  viewer: 'studio.viewer',
  viewsShow: 'studio.views.show',
} as const

export const isStage = (value: string): value is StageId => (STAGES as readonly string[]).includes(value)

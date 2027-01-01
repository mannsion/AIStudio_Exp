import type { Cover, EntityState, PropCondition, Scene, SceneConditions, Space, Surface, Wetness } from '../contracts/types'

/**
 * The physical facts of a scene: where it is, the weather, the cover and the ground, plus the prop and wetness states that follow
 * from them. This is the one vocabulary the rules, the prompts (H3 and the picture engines) and the script supervisor share, so a
 * rainy platform cannot be written one way and drawn another.
 */

/** A scene that says nothing about its conditions is outdoors on a mild, dry, still day with no cover. */
export const DEFAULT_CONDITIONS: SceneConditions = {
  space: 'outdoor',
  weather: { rain: 'none', wind: 'none', temperature: 'mild' },
  cover: 'none',
  surface: 'dry',
}

export const SPACES: readonly Space[] = ['indoor', 'outdoor', 'sheltered', 'vehicle']
export const COVERS: readonly Cover[] = ['none', 'shelter', 'awning', 'canopy', 'doorway', 'umbrella', 'vehicle']
export const SURFACES: readonly Surface[] = ['dry', 'wet', 'icy', 'muddy']
export const RAIN: readonly SceneConditions['weather']['rain'][] = ['none', 'drizzle', 'rain', 'downpour']
export const WIND: readonly SceneConditions['weather']['wind'][] = ['none', 'light', 'strong']
export const TEMPERATURE: readonly SceneConditions['weather']['temperature'][] = ['freezing', 'cold', 'mild', 'warm', 'hot']
export const WETNESS: readonly Wetness[] = ['dry', 'damp', 'soaked']
export const CONTENTS: readonly NonNullable<PropCondition['contents']>[] = ['full', 'half', 'empty']

/** A scene's conditions, with the defaults for an older scene that has none. */
export const conditionsOf = (scene: Pick<Scene, 'conditions'>): SceneConditions => scene.conditions ?? DEFAULT_CONDITIONS

/** Conditions as a change over the current ones (the weather is merged field by field). */
export function withConditions(base: SceneConditions, patch: Omit<Partial<SceneConditions>, 'weather'> & { weather?: Partial<SceneConditions['weather']> }): SceneConditions {
  return {
    ...base,
    ...patch,
    weather: { ...base.weather, ...patch.weather ?? {} },
  }
}

/** A scene's conditions as one line for the State: "outdoors, heavy rain, no cover, wet ground, cold". */
export function conditionsWords(scene: Pick<Scene, 'conditions'>): string {
  const c = conditionsOf(scene)
  const rain = c.weather.rain === 'none' ? 'no rain' : c.weather.rain === 'drizzle' ? 'drizzle' : c.weather.rain === 'rain' ? 'rain' : 'heavy rain'
  const wind = c.weather.wind === 'none' ? '' : `, ${c.weather.wind} wind`
  const cover = c.cover === 'none' ? 'no cover' : `${c.cover}`
  return `${c.space}, ${rain}, ${cover}, ${c.surface} ground, ${c.weather.temperature}${wind}`
}

/** The environment as a sentence H3 and the picture engines read before the action: the place, the weather and what it does to it. */
export function environmentWords(scene: Pick<Scene, 'conditions' | 'time' | 'place'>, place?: string | null): string {
  const c = conditionsOf(scene)
  const where = place ? `at ${place}` : 'here'
  const time = scene.time?.trim() ? ` at ${scene.time.trim()}` : ''
  const rain = c.weather.rain === 'none'
    ? 'No rain.'
    : c.weather.rain === 'drizzle'
      ? 'A light drizzle falls.'
      : c.weather.rain === 'rain'
        ? 'Rain falls steadily.'
        : 'Heavy rain pours down.'
  const cover = c.cover === 'none'
    ? 'There is no cover from the weather.'
    : c.cover === 'umbrella'
      ? 'An open umbrella is the only cover.'
      : `There is cover under the ${c.cover}.`
  const ground = c.surface === 'dry' ? 'The ground is dry.' : `The ground is ${c.surface}.`
  const air = c.weather.temperature === 'freezing' ? 'The air is freezing.' : c.weather.temperature === 'cold' ? 'The air is cold.' : c.weather.temperature === 'hot' ? 'The air is hot.' : ''
  const wind = c.weather.wind === 'strong' ? 'A strong wind drives the weather sideways.' : c.weather.wind === 'light' ? 'A light wind moves the air.' : ''
  const head = `${c.space === 'indoor' ? 'Indoors' : c.space === 'vehicle' ? 'In a vehicle' : c.space === 'sheltered' ? 'Under shelter' : 'Outdoors'} ${where}${time}.`
  // inside, the weather is outside: only the rain is seen or heard through the windows; the cover, the ground, the air and the wind
  // are the outside's (a take told "the ground is wet" indoors wets the floor)
  if (c.space === 'indoor' || c.space === 'vehicle') {
    const outside = c.weather.rain === 'none' ? '' : `Outside, ${lowerFirst(rain)}`
    return [head, outside, c.note?.trim() ?? ''].filter(Boolean).join(' ')
  }
  return [head, rain, cover, ground, air, wind, c.note?.trim() ?? ''].filter(Boolean).join(' ')
}

const lowerFirst = (text: string) => text ? text.charAt(0).toLowerCase() + text.slice(1) : text

/** How wet something is, as words for a picture or a take. */
export const wetnessWords = (wetness: Wetness | undefined): string => wetness === 'soaked' ? 'soaked through' : wetness === 'damp' ? 'damp' : ''

/** A prop's physical state as words: "open, half full, still hot", "closed", "empty". */
export function propWords(prop: PropCondition | undefined): string {
  if (!prop) return ''
  const words: string[] = []
  if (prop.open === true) words.push('open')
  if (prop.open === false) words.push('closed')
  if (prop.contents === 'full') words.push('full')
  else if (prop.contents === 'half') words.push('half full')
  else if (prop.contents === 'empty') words.push('empty')
  if (prop.hot) words.push('still hot')
  if (prop.spill) words.push('spilled')
  return words.join(', ')
}

/** Whether water is falling hard enough to matter. */
export const raining = (conditions: SceneConditions): boolean => conditions.weather.rain === 'rain' || conditions.weather.rain === 'downpour'

/** Whether the place is open to the weather (outdoors, or sheltered but not enclosed). */
export const exposed = (conditions: SceneConditions): boolean => conditions.space === 'outdoor' || conditions.space === 'sheltered'

/** Whether the place itself keeps the weather off (not counting an umbrella someone holds). */
export const covered = (conditions: SceneConditions): boolean => conditions.cover === 'shelter' || conditions.cover === 'awning' || conditions.cover === 'canopy' || conditions.cover === 'doorway' || conditions.cover === 'vehicle' || conditions.space === 'indoor' || conditions.space === 'sheltered' || conditions.space === 'vehicle'

/** A state's own wetness, defaulting to dry. */
export const wetnessOf = (state: Pick<EntityState, 'wetness'>): Wetness => state.wetness ?? 'dry'

/** An object's prop state, empty when it has none. */
export const propOf = (state: Pick<EntityState, 'prop'>): PropCondition => state.prop ?? {}

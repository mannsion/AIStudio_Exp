import type { Entity, EntityState, Scene, ScriptsSession, Shot, StateSnapshot } from '../contracts/types'
import { conditionsOf, covered, exposed, propOf, raining, wetnessOf } from './conditions'
import { scriptStates, type RuleProblem, type ShotStates } from './state'

/**
 * The script supervisor: the physical common sense the rules engine cannot see from hands and postures alone. A scene says where it
 * is, the weather, the cover and the ground; an object says whether it is open, full or hot; a person says whether they are wet. From
 * those facts this finds the things a person would never do: hold a closed umbrella in a downpour, carry an open coffee through the
 * rain, stand soaked indoors with no explanation, or promise an umbrella that nobody opens. Pure: the session and its states in,
 * warnings with the call that fixes them out.
 */

const UMBRELLA = /\b(umbrella|parasol|brolly)\b/i
const DRINK = /\b(cup|coffee|tea|drink|glass|bottle|flask|mug)\b/i
const WEATHER_WORDS = /\b(rain|raining|rainy|downpour|storm|snow|sleet|wind|windy|fog|heat|hot|cold|freezing|night|drizzle)\b/i

const entityOf = (session: ScriptsSession, id: string | null): Entity | null => id ? session.entities.find((entity) => entity.id === id) ?? null : null
const nameOf = (session: ScriptsSession, id: string | null): string => entityOf(session, id)?.name ?? id ?? ''

/** What an object is, in its name and card, so an umbrella is known without a kind of its own. */
const wordsOf = (entity: Entity | null): string => entity ? `${entity.name} ${entity.card}` : ''

function problem(scene: Scene, shot: Shot, entity: string | null, message: string, fix: string): RuleProblem {
  return { level: 'warning', code: 'plausibility', scene: scene.id, shot: shot.id, entity, event: null, message, fix }
}

/** Every present object a hand holds, as the holder and the object. */
function heldThings(state: StateSnapshot): { holder: EntityState; object: EntityState }[] {
  const out: { holder: EntityState; object: EntityState }[] = []
  for (const person of Object.values(state)) {
    if (!person.present || person.offscreen) continue
    for (const side of ['left', 'right'] as const) {
      const hand = person.hands?.[side]
      if (hand?.action !== 'holding' || !hand.target) continue
      const thing = state[hand.target]
      if (thing?.present) out.push({ holder: person, object: thing })
    }
  }
  return out
}

/** Whether anyone on screen has an open umbrella (the scene's own cover can be an umbrella someone holds). */
function openUmbrella(state: StateSnapshot, session: ScriptsSession): boolean {
  return Object.values(state).some((one) => {
    const entity = entityOf(session, one.entity)
    return one.present && !one.offscreen && UMBRELLA.test(wordsOf(entity)) && propOf(one).open === true
  })
}

/**
 * The physical problems of one shot's start and end states: what the weather does to people and props, and what the props say the
 * people are not doing. Warnings only: the script can always choose to show someone caught in the rain, but it has to mean it.
 */
export function plausibilityOf(session: ScriptsSession, scene: Scene, shot: Shot, states: ShotStates): RuleProblem[] {
  const out: RuleProblem[] = []
  const c = conditionsOf(scene)
  const wet = exposed(c) && raining(c) && !covered(c)
  const wetScene = c.surface === 'wet' || c.surface === 'muddy'
  // a scene that talks about weather but never states it: no umbrella, coat or shelter can be checked
  if (!scene.conditions && WEATHER_WORDS.test(`${scene.time} ${scene.prose}`)) {
    out.push({
      level: 'warning', code: 'conditions', scene: scene.id, shot: shot.id, entity: null, event: null,
      message: `This scene's words mention weather or light, but it has no conditions, so its shots cannot keep them straight`,
      fix: 'Set the scene conditions: space, rain, wind, temperature, cover and ground',
    })
  }
  // the place promises an umbrella as the only cover: someone must be holding one, open
  if (c.cover === 'umbrella' && !openUmbrella(states.start, session) && !openUmbrella(states.end, session)) {
    out.push(problem(scene, shot, null, 'The scene says an open umbrella is the cover, but nobody on screen has an open umbrella', 'Open one with an open action, or give the scene another cover'))
  }
  for (const [which, state] of [['start', states.start], ['end', states.end]] as const) {
    for (const person of Object.values(state)) {
      const entity = entityOf(session, person.entity)
      if (entity?.kind !== 'character' || !person.present || person.offscreen) continue
      // outdoors in heavy weather with no cover: the clothes and hair are wet unless the story says they have just stepped out
      if (wet && wetnessOf(person) === 'dry' && shot.seconds >= 8) {
        out.push(problem(scene, shot, entity.id, `${entity.name} is outdoors in ${c.weather.rain === 'downpour' ? 'heavy rain' : 'rain'} with ${c.cover === 'none' ? 'no cover' : c.cover} but stays dry`, `Make ${entity.name} soaked or damp, put them under cover, or give them an open umbrella`))
      }
      // soaked through in freezing air is a real danger, not a texture: the story has to account for it
      if (exposed(c) && c.weather.temperature === 'freezing' && wetnessOf(person) === 'soaked') {
        out.push(problem(scene, shot, entity.id, `${entity.name} is soaked through in freezing air`, `Get ${entity.name} out of the weather, into dry clothes or under cover; a soaked coat in freezing air is dangerous`))
      }
      // soaked indoors with no sign of coming in from the weather
      if (!exposed(c) && wetnessOf(person) === 'soaked') {
        out.push(problem(scene, shot, entity.id, `${entity.name} is soaked through indoors, with no rain in the scene to explain it`, `Dry them, or show them taking off the wet coat; wet clothes do not dry instantly`))
      }
    }
    for (const { holder, object: thing } of heldThings(state)) {
      const entity = entityOf(session, thing.entity)
      const holderEntity = entityOf(session, holder.entity)
      if (!entity || !holderEntity) continue
      const words = wordsOf(entity)
      const prop = propOf(thing)
      // an umbrella held shut in the rain, or open with no rain, is the exact kind of detail a person notices
      if (UMBRELLA.test(words)) {
        if (wet && prop.open !== true) out.push(problem(scene, shot, entity.id, `${holderEntity.name} holds ${entity.name} closed in the ${c.weather.rain === 'downpour' ? 'downpour' : 'rain'}, with no other cover`, `Open ${entity.name} with an open action, or put ${holderEntity.name} under cover`))
        else if (!rainedOn(c) && prop.open === true) out.push(problem(scene, shot, entity.id, `${holderEntity.name} holds ${entity.name} open, but there is no rain here`, `Close ${entity.name} or take the scene's weather out of the words`))
        else if (c.space === 'indoor' || c.space === 'vehicle') out.push(problem(scene, shot, entity.id, `${holderEntity.name} holds ${entity.name} open indoors`, `Close ${entity.name} before going inside`))
        else if (exposed(c) && c.weather.wind === 'strong' && prop.open === true) out.push(problem(scene, shot, entity.id, `${holderEntity.name} holds ${entity.name} open in a strong wind`, `Show the wind fighting it, or use the place's cover instead`))
      }
      // an open drink in the rain: the cup fills, the coffee goes cold, the paper gives way
      if (DRINK.test(words) && wet && prop.contents !== 'empty' && prop.open !== false) {
        out.push(problem(scene, shot, entity.id, `${holderEntity.name} carries ${entity.name} open in the ${c.weather.rain === 'downpour' ? 'downpour' : 'rain'}, with no cover`, `Put ${holderEntity.name} under cover, cover the drink, or make it empty by the time they step into the weather`))
      }
      if (DRINK.test(words) && prop.hot === true && wet && !covered(c)) {
        out.push(problem(scene, shot, entity.id, `${holderEntity.name} holds ${entity.name} hot in the cold rain, with nothing keeping the heat in`, `Put ${holderEntity.name} under cover, or let the drink go cold`))
      }
      // wet ground and dry footwear is not visible in the text, but soaked-through props track the weather over a scene
      if (wetScene && wet && wetnessOf(thing) === 'dry' && UMBRELLA.test(words) && prop.open === true) {
        out.push(problem(scene, shot, entity.id, `${holderEntity.name}'s open ${entity.name} stays dry in the rain`, `Let it be damp or soaked like everything else out there`))
      }
    }
    // a character's own wetness changing without a reason between the ends of one shot is the subtle continuity break
    if (which === 'end') {
      for (const person of Object.values(state)) {
        const before = states.start[person.entity]
        const entity = entityOf(session, person.entity)
        if (!before || !entity || entity.kind !== 'character' || !person.present || person.offscreen) continue
        if (wetnessOf(before) === 'soaked' && wetnessOf(person) === 'dry' && !covered(c)) {
          out.push(problem(scene, shot, entity.id, `${entity.name} is soaked at the start of the shot and dry by its end, with no shelter or time passing`, 'Keep the wetness through the shot; drying takes a change of clothes, a towel or a cut in time'))
        }
      }
    }
  }
  return out
}

/** Whether the weather is actually falling on the scene's cover. */
const rainedOn = (c: ReturnType<typeof conditionsOf>): boolean => exposed(c) && raining(c)

/** Every shot's plausibility problems, in story order. */
export function plausibilityProblems(session: ScriptsSession, states?: Map<string, ShotStates>): RuleProblem[] {
  const all = states ?? scriptStates(session)
  const out: RuleProblem[] = []
  for (const scene of session.scenes) {
    for (const shot of session.shots.filter((one) => one.scene === scene.id)) {
      const shotStates = all.get(shot.id)
      if (shotStates) out.push(...plausibilityOf(session, scene, shot, shotStates))
    }
  }
  return out
}

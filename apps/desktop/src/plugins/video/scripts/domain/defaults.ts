import type { SetupLevel } from '~/lib/picture-setup'
import { KIND_VIEWS } from '../contracts/types'
import type { Appearance, Camera, EngineChoice, Entity, EntityKind, EntityState, Scene, ScriptFlow, ScriptsSession, Shot } from '../contracts/types'
import { choiceOf, DEFAULT_EDIT_ENGINE, resolveJob } from './pictures'
import { DEFAULT_CONDITIONS } from './conditions'

/**
 * The starting shapes of Video › Scripts: a new session, entity, appearance, scene and shot, and the neutral camera and entity state
 * the rules engine starts from. Ids are always handed in (the server makes them), so these stay pure and tests can fix them.
 */

/** The fields a caller really gave (an explicit `undefined` never replaces a default). */
const given = <T extends object>(input: T): Partial<T> => Object.fromEntries(Object.entries(input).filter(([, value]) => value !== undefined)) as Partial<T>

/** The canvas a new script starts on when none is chosen: H3's 16:9 shape on the Fast canvas (1216×704: fewer VAE tiles, about 15% faster than 1344×768); a session keeps the canvas it has. */
export const CANVAS = { width: 1216, height: 704 }

/** The engine the editing job runs on when no level picks one (domain/pictures.ts). */
export { DEFAULT_EDIT_ENGINE } from './pictures'
/** A script's edit engine: what its editing job resolves to. */
export const editEngineOf = (session: Pick<ScriptsSession, 'id' | 'settings'>): string => editOn(session).engine

/**
 * Whether adult content is on for a script: the workspace allows it (its NSFW setting, the ceiling nothing bypasses) and the script
 * is set adult (`settings.adult`, off by default). With either off nobody is drawn bare and no adult LoRA is used.
 */
export const adultOf = (session: Pick<ScriptsSession, 'settings'>, workspaceAllows: boolean): boolean =>
  workspaceAllows === true && (session.settings as ScriptsSession['settings'] & { adult?: boolean }).adult === true

/** How a script's shots are made: its own choice, else one scene drawing per shot. */
export const flowOf = (session: Pick<ScriptsSession, 'settings'>): ScriptFlow => session.settings.flow ?? 'shots'

type Levels = readonly SetupLevel[]
type Who = Pick<Entity, 'id' | 'name' | 'pictures' | 'engines'> | null | undefined
const NO_LEVELS: Levels = []

/**
 * The engine, model and LoRAs an entity's first drawing (its front, a place's wide plate) is generated on: the drawing job's chain
 * (domain/pictures.ts), with the workspace's picture defaults when the caller passes them (server/pictures.ts reads them).
 */
export function drawOn(session: Pick<ScriptsSession, 'id' | 'settings'>, entity?: Who, workspace: Levels = NO_LEVELS): EngineChoice {
  return choiceOf(resolveJob(session, workspace, 'draw', entity).values)
}

/** The engine, model and LoRAs an entity's other views and edits run on (and, with no entity, every scene drawing): the editing job's chain. */
export function editOn(session: Pick<ScriptsSession, 'id' | 'settings'>, entity?: Who, workspace: Levels = NO_LEVELS): EngineChoice {
  return choiceOf(resolveJob(session, workspace, 'edit', entity).values)
}

/** The engine, model and LoRAs a character's bare references are generated on while the workspace allows adult content: the bare job's chain. */
export function bareOn(session: Pick<ScriptsSession, 'id' | 'settings'>, entity?: Who, workspace: Levels = NO_LEVELS): EngineChoice {
  return choiceOf(resolveJob(session, workspace, 'bare', entity).values)
}

/** A new script: its drawing job starts from `imageEngine`; an edit engine named here is its editing job's own choice (else Qwen-Image 2.1). */
export function newSession(input: { id: string; name: string; now: number; preset: string; imageEngine: string; editEngine?: string; flow?: ScriptFlow }): ScriptsSession {
  return {
    id: input.id,
    name: input.name,
    revision: 0,
    story: { logline: '', premise: '', style: '' },
    entities: [],
    scenes: [],
    shots: [],
    settings: { flow: input.flow ?? 'shots', imageEngine: input.imageEngine, imageModel: null, pictures: input.editEngine && input.editEngine !== DEFAULT_EDIT_ENGINE ? { edit: { engine: input.editEngine } } : {}, preset: input.preset, canvas: { ...CANVAS }, videoLorasFollowPages: true },
    drive: null,
    overrides: null,
    createdAt: input.now,
    updatedAt: input.now,
  }
}

/** An appearance with an empty drawing slot for every view its kind is drawn in. */
export function newAppearance(kind: EntityKind, input: { id: string; label: string; description?: string; scenes?: string[] }, id: () => string): Appearance {
  return {
    id: input.id,
    label: input.label,
    description: input.description ?? '',
    scenes: [...input.scenes ?? []],
    drawings: KIND_VIEWS[kind].map((view) => ({ id: id(), view, side: null, item: null })),
  }
}

/** An entity with its one appearance, "As written": what the card says, before any scene changes it. */
export function newEntity(input: { id: string; kind: EntityKind; name: string; now: number; card?: string; voice?: string }, id: () => string): Entity {
  return {
    id: input.id,
    kind: input.kind,
    name: input.name,
    card: input.card ?? '',
    voice: input.voice ?? '',
    voiceItem: null,
    appearances: [newAppearance(input.kind, { id: id(), label: 'As written' }, id)],
    zones: [],
    createdAt: input.now,
    updatedAt: input.now,
  }
}

export function newScene(input: Partial<Scene> & { id: string; title: string; now: number }): Scene {
  const { now, ...fields } = input
  return {
    place: null,
    time: '',
    prose: '',
    present: [],
    appearances: {},
    start: {},
    conditions: { ...DEFAULT_CONDITIONS, weather: { ...DEFAULT_CONDITIONS.weather } },
    timePassed: false,
    ...given(fields),
    createdAt: now,
    updatedAt: now,
  } as Scene
}

/** The camera a shot starts with: a medium three-quarter view at eye height that does not move. */
export function defaultCamera(): Camera {
  return { angle: 'three-quarter', height: 'eye', framing: 'medium', move: 'static', side: null, subject: null }
}

export function newShot(input: Partial<Shot> & { id: string; scene: string; now: number }): Shot {
  const { now, ...fields } = input
  return {
    name: '',
    seconds: 5,
    events: [],
    camera: defaultCamera(),
    model: 'auto',
    continues: false,
    pins: { first: null, last: null, references: null },
    promptOverride: null,
    chosenTake: null,
    rev: 1,
    ...given(fields),
    createdAt: now,
    updatedAt: now,
  } as Shot
}

/** An entity present, standing, facing the camera, hands free, nowhere in particular: the state a scene starts from when it says nothing. */
export function defaultState(entity: Entity): EntityState {
  return {
    entity: entity.id,
    present: true,
    where: { zone: null, on: null },
    posture: 'standing',
    facing: 'camera',
    hands: { left: { action: 'free', target: null }, right: { action: 'free', target: null } },
    gaze: null,
    expression: '',
    appearance: null,
    heldBy: null,
    wearing: [],
    wetness: 'dry',
  }
}

import type { FileKind, LayerId, RunFile } from '../contracts/types'

/**
 * What each file a grow op writes is (infrastructure/anatomy/docs/grow.md, the stage table): its role, kind, viewer layer and label.
 * Stages read their inputs from upstream runs by these roles, so the names here and the op's file names are one table.
 */
export type FileInfo = { role: string; kind: FileKind; layer: LayerId | null; label: string }

const KNOWN: Record<string, FileInfo> = {
  'sculpt.glb': { role: 'sculpt', kind: 'mesh', layer: 'mold', label: 'Sculpt' },
  'mold.glb': { role: 'mold', kind: 'mesh', layer: 'mold', label: 'Mold (the sculpt, cleaned and measured)' },
  'mold.json': { role: 'mold-facts', kind: 'data', layer: null, label: 'Mold measurements' },
  'landmarks.json': { role: 'landmarks', kind: 'data', layer: null, label: 'Landmarks' },
  'fit.json': { role: 'fit', kind: 'data', layer: null, label: 'Body fit' },
  'skeleton.json': { role: 'skeleton-data', kind: 'data', layer: null, label: 'Skeleton joints' },
  'skeleton.glb': { role: 'skeleton', kind: 'mesh', layer: 'skeleton', label: 'Skeleton' },
  'proxy.glb': { role: 'proxy', kind: 'mesh', layer: null, label: 'Fitted body' },
  // the flesh stage's first op (`grow_body`): the body boundary fitted to the sculpt, which the flesh is grown inside and the skin is solved over
  'body.npz': { role: 'body-data', kind: 'data', layer: null, label: 'Body boundary fit' },
  'body.glb': { role: 'body', kind: 'mesh', layer: 'skin', label: 'Body boundary (fitted to the sculpt)' },
  'skin.glb': { role: 'skin', kind: 'mesh', layer: 'skin', label: 'Skin' },
  'skin.hi.glb': { role: 'skin-detail', kind: 'mesh', layer: 'skin', label: 'Skin with fine detail' },
  'skin.npz': { role: 'skin-data', kind: 'data', layer: null, label: 'Skin solve' },
  // the fine skin: the solved skin subdivided once and laid on the sculpt's forms, the surface the rig draws and its relief map is baked against
  'skin.fine.npz': { role: 'skin-fine', kind: 'data', layer: null, label: 'Fine skin (the surface the rig draws)' },
  'skin.fine.glb': { role: 'skin-fine-mesh', kind: 'mesh', layer: 'skin', label: 'Fine skin' },
  'skin.normal.png': { role: 'skin-normal', kind: 'image', layer: null, label: 'Skin relief and micro-pore normal map' },
  'skin.orm.png': { role: 'skin-orm', kind: 'image', layer: null, label: 'Skin PBR cavity occlusion and roughness map' },
  'skin.deviation.glb': { role: 'deviation', kind: 'mesh', layer: 'skin', label: 'Distance from the sculpt' },
  'skin.trust.glb': { role: 'trust', kind: 'mesh', layer: 'skin', label: 'Where the sculpt is trusted' },
  'hair.glb': { role: 'hair', kind: 'mesh', layer: 'hair', label: 'Hair as sculpted (where the hair is)' },
  'hair.painted.glb': { role: 'hair-painted', kind: 'mesh', layer: 'hair', label: 'Painted hair' },
  // the hair stage: what the hair model (HairDeck, engine `hair`) drew, on its own head, kept as it came
  'hairdeck/hair.glb': { role: 'hair-cards', kind: 'mesh', layer: null, label: 'Hair cards as drawn (on the model\'s own head)' },
  'hairdeck/head.glb': { role: 'hair-proxy', kind: 'mesh', layer: null, label: 'Hair on the model\'s head' },
  'hairdeck/chains.json': { role: 'hair-chains-raw', kind: 'data', layer: null, label: 'Spring chains as drawn' },
  'hairdeck/cards.json': { role: 'hair-cards-data', kind: 'data', layer: null, label: 'Hair cards as drawn' },
  'hairdeck/hair_rig.npz': { role: 'hair-rig-raw', kind: 'data', layer: null, label: 'Cards, chains and skinning as drawn' },
  'hairdeck/prep.png': { role: 'hair-preview', kind: 'image', layer: null, label: 'What the hair model saw and drew' },
  // the hair fitted to the character's head (`grow_hair`, the hair stage's fit step)
  'hair.cards.glb': { role: 'hair-fitted', kind: 'mesh', layer: 'hair', label: 'Hair' },
  'hair.rig.json': { role: 'hair-chains', kind: 'data', layer: null, label: 'Hair chains and weights' },
  'raw.glb': { role: 'raw', kind: 'mesh', layer: null, label: 'Raw sculpt triangles' },
  // the head ring (`grow_bust` in the views stage, `grow_graft` in the sculpt stage): roles of their own, so a stage that reads the
  // body's sculpt, views or contact sheet by role never picks up the head's
  'bust.glb': { role: 'bust', kind: 'mesh', layer: null, label: 'The bust cut from the guess (head ring, unit frame)' },
  'bust.json': { role: 'bust-facts', kind: 'data', layer: null, label: 'The bust\'s cuts and its frame' },
  'bust.look.png': { role: 'bust-look', kind: 'image', layer: null, label: 'Contact sheet of the bust\'s cuts' },
  'body.sculpt.glb': { role: 'body-sculpt', kind: 'mesh', layer: null, label: 'Sculpt of the body, before the head was grafted' },
  'bust.sculpt.glb': { role: 'bust-sculpt', kind: 'mesh', layer: null, label: 'Sculpt of the head ring (unit frame)' },
  'bust.raw.glb': { role: 'bust-raw', kind: 'mesh', layer: null, label: 'Raw triangles of the head ring\'s sculpt' },
  'graft.json': { role: 'graft', kind: 'data', layer: null, label: 'How the head was grafted onto the body' },
  'graft.look.png': { role: 'graft-look', kind: 'image', layer: null, label: 'Contact sheet of the graft' },
  'bones.glb': { role: 'bones', kind: 'mesh', layer: 'bones', label: 'Bones' },
  'muscles.glb': { role: 'muscles', kind: 'mesh', layer: 'muscles', label: 'Muscles' },
  'fat.glb': { role: 'fat', kind: 'mesh', layer: 'fat', label: 'Fat' },
  'layers.glb': { role: 'layers', kind: 'mesh', layer: null, label: 'Every layer in one file' },
  'albedo.png': { role: 'albedo', kind: 'image', layer: null, label: 'Skin colour map' },
  'face.normal.png': { role: 'face-normal', kind: 'image', layer: null, label: 'Portrait AI face normal detail' },
  'painted.glb': { role: 'painted', kind: 'mesh', layer: 'paint', label: 'Painted skin' },
  'character.glb': { role: 'character', kind: 'mesh', layer: 'character', label: 'Rigged character' },
  'eyes.json': { role: 'eyes', kind: 'data', layer: null, label: 'Eye colours measured' },
  // the motion stage: the rig the motion models move (made from this character), and what the motion model wrote, kept as it came
  'rig.glb': { role: 'engine-rig', kind: 'mesh', layer: null, label: 'The rig the motion models move (this character\'s skeleton and skin as 52 Mixamo joints)' },
  'rig.json': { role: 'engine-rig-map', kind: 'data', layer: null, label: 'Which joint of the character each Mixamo joint is' },
  'engine/clip.glb': { role: 'engine-clip', kind: 'mesh', layer: null, label: 'The motion model\'s clip, on its rig' },
  'engine/curves.json': { role: 'engine-curves', kind: 'data', layer: null, label: 'The motion model\'s joint curves' },
  'engine/soma.npz': { role: 'engine-source', kind: 'data', layer: null, label: 'Kimodo\'s own motion, before it was fitted to the rig' },
  'engine/motion.npz': { role: 'engine-source', kind: 'data', layer: null, label: 'FlowHMR\'s motion recovered from the video' },
  'engine/motion-original.npz': { role: 'engine-source-original', kind: 'data', layer: null, label: 'FlowHMR\'s motion before its cleanup' },
  'engine/motion.json': { role: 'engine-source-facts', kind: 'data', layer: null, label: 'What FlowHMR followed (the video\'s hash and frame rate, its settings)' },
  // the video model's part of a motion run: the picture H3 was shown, what it was asked and its film
  'reference.png': { role: 'motion-reference', kind: 'image', layer: null, label: 'The character as the video model was shown her' },
  'reference.json': { role: 'motion-reference-facts', kind: 'data', layer: null, label: 'How the reference picture was drawn and its margins' },
  'h3/request.json': { role: 'motion-h3-request', kind: 'data', layer: null, label: 'What MiniMax H3 was asked: prompt, canvas, seed, recipe' },
  'h3/points.json': { role: 'motion-film-points', kind: 'data', layer: null, label: 'The body points read in the film (every 6th frame), which the carried motion is fitted to' },
  'h3/clip.mp4': { role: 'motion-h3-clip', kind: 'data', layer: null, label: 'The film MiniMax H3 made for motion capture' },
  'proto/clip.glb': { role: 'proto-clip', kind: 'mesh', layer: null, label: 'Physics-polished clip from ProtoMotions 3' },
  'proto/curves.json': { role: 'proto-curves', kind: 'data', layer: null, label: 'Physics-polished joint curves from ProtoMotions 3' },
  'motion.json': { role: 'motion', kind: 'data', layer: null, label: 'What was made, from what, and the joint map used' },
  'look.png': { role: 'look', kind: 'image', layer: null, label: 'Contact sheet' },
}

const kindOf = (name: string): FileKind => /\.(png|jpe?g|webp)$/i.test(name) ? 'image' : /\.(glb|gltf|obj|ply)$/i.test(name) ? 'mesh' : 'data'

/** A written file's role, kind, layer and label, by its name. A metrics file is role `metrics`; anything unknown keeps its stem. */
export function fileInfo(name: string): FileInfo {
  const known = KNOWN[name]
  if (known) return known
  if (/\.metrics\.json$/i.test(name)) return { role: 'metrics', kind: 'data', layer: null, label: 'Measurements and checks' }
  const stem = name.replace(/\.[^.]+$/, '')
  return { role: stem, kind: kindOf(name), layer: null, label: stem }
}

/** The run file record for `name` (no view, before its size is known). */
export const runFileOf = (name: string): Omit<RunFile, 'bytes'> => ({ path: name, ...fileInfo(name), view: null })

/** A file's media type, by its name. */
export const mediaType = (name: string) =>
  /\.png$/i.test(name) ? 'image/png' : /\.jpe?g$/i.test(name) ? 'image/jpeg' : /\.webp$/i.test(name) ? 'image/webp' : /\.glb$/i.test(name) ? 'model/gltf-binary'
    : /\.json$/i.test(name) ? 'application/json' : /\.mp4$/i.test(name) ? 'video/mp4' : /\.jsonl$/i.test(name) ? 'application/x-ndjson' : /\.txt$/i.test(name) ? 'text/plain' : 'application/octet-stream'

/** A path inside a run's folder: slash-separated names of letters, digits, dots, dashes and underscores, never `..`. */
const SEGMENT = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,119}$/
export function isRunPath(path: string): boolean {
  if (!path || path.length > 400) return false
  const parts = path.split('/')
  return parts.length <= 4 && parts.every((part) => SEGMENT.test(part) && !part.includes('..'))
}

/** A view of a views run as the grow ops read it: its camera row, its picture, and the flat name the ops read the picture by. */
export type ViewFile<T> = { id: string; name: string; row: Record<string, unknown>; picture: T }

/**
 * The views of a views run's `cameras.json` with their pictures, in the table's order, read by the ops under each row's `file`.
 * `colours` picks which picture of a camera: `true` is the character's own colours (the run's `reference` image, 2048 px: what
 * the skeleton and the paint read), `sculpt` the copy made for the sculptor (the `view` image, 1024 px, its dark hair and eyes
 * lifted so their shape can be read); a run made before the references were kept gives its `view` either way. Both share one
 * framing, so one camera row serves both. Throws in words when the table lists no views, a row has no picture, or its `file` is
 * not a flat PNG name.
 */
export function viewFiles<T extends { role: string; kind: FileKind; view: string | null }>(rows: unknown, files: readonly T[], colours: 'true' | 'sculpt' = 'sculpt'): ViewFile<T>[] {
  if (!Array.isArray(rows) || !rows.length) throw new Error('The views run\'s cameras.json lists no views.')
  const of = (role: string, id: string) => files.find((file) => file.role === role && file.kind === 'image' && file.view === id)
  return rows.map((entry: unknown) => {
    const row = entry && typeof entry === 'object' && !Array.isArray(entry) ? entry as Record<string, unknown> : {}
    const id = typeof row.id === 'string' ? row.id : ''
    const picture = id ? (colours === 'true' ? of('reference', id) : undefined) ?? of('view', id) : undefined
    if (!picture) throw new Error(`The views run has no picture for camera ${id || '(unnamed)'}.`)
    if (typeof row.file !== 'string' || !/^[A-Za-z0-9_][A-Za-z0-9_.-]*\.png$/.test(row.file)) throw new Error(`The views run's camera ${id} names no picture file.`)
    return { id, name: row.file, row, picture }
  })
}

/** The vision record of a design run's picture (`design`: the body, `portrait`: the face): by its role, else by its file name. */
export function pointsFile<T extends { path: string; role: string }>(files: readonly T[], which: 'design' | 'portrait'): T | null {
  const role = which === 'design' ? 'design-points' : 'portrait-points'
  const name = which === 'design' ? 'concept.vision.json' : 'portrait.vision.json'
  return files.findLast((file) => file.role === role) ?? files.findLast((file) => file.path === name) ?? null
}

/**
 * The head ring's files in a views run (`bust/…`): each the body ring's file of the same name and kind, under a role of its own, so the
 * sculpt, skeleton, skin and paint stages, which find the body's views by role, never read a head view.
 */
export const HEAD_RING_ROLES = {
  view: 'bust-view', reference: 'bust-reference', guide: 'bust-guide', render: 'bust-render', drawn: 'bust-drawn',
  framed: 'bust-framed', fit: 'bust-fit', sheet: 'bust-sheet', cameras: 'bust-cameras',
} as const
export type HeadRingRole = keyof typeof HEAD_RING_ROLES

/** Where the head ring keeps a file inside its views run: under `bust/` (`bust/views/view00_azim000.png`, `bust/framed.png`). */
export const headRingPath = (path: string) => `bust/${path}`

/** Whether a views run has a head ring: the bust's views and the bust itself (`bust.glb`, `bust.json`) are all there. */
export function hasHeadRing(files: readonly { role: string; kind: FileKind }[]): boolean {
  return files.some((file) => file.role === HEAD_RING_ROLES.view && file.kind === 'image') && files.some((file) => file.role === 'bust' && file.kind === 'mesh')
    && files.some((file) => file.role === 'bust-facts')
}

/**
 * A views run's files as one ring shows them: `body` the run's files as they are; `head` only the head ring's, each under the body
 * ring's role (`bust-view` as `view`…), so the head ring is read by the same code as the body's.
 */
export function ringFiles<T extends { role: string }>(files: readonly T[], ring: 'body' | 'head'): T[] {
  if (ring === 'body') return [...files]
  const back = new Map(Object.entries(HEAD_RING_ROLES).map(([role, own]) => [own as string, role]))
  return files.flatMap((file) => back.has(file.role) ? [{ ...file, role: back.get(file.role)! }] : [])
}

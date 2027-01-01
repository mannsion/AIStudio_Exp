import type { Gate, Metric, StageId } from '../contracts/types'

/**
 * The hair stage's rules as data (server/stages/hair.ts runs them): whether there is hair to make (the design has a hair picture),
 * the picture the hair model (HairDeck, engine `hair`; its arguments are server/gen/args.ts `hairArgs`) reads, what it wrote and where each file is
 * kept, its numbers and its check, what the fit reads, and what the rig is sent for hair. Pure, tested in tests/characters/hair.test.ts.
 */

/** What a run says when the design has no hair picture, and the whole of what it does. */
export const BALD_NOTE = 'The design has no hair picture (its brief describes no hair): nothing to make, the character is bald.'
/** What a run says when the character has no design to read the hair from (a brought-in sculpt). */
export const NO_DESIGN_NOTE = 'No design: there is no picture to read the hair from. Nothing is made; the character is rigged without hair.'

/**
 * The one picture the hair model reads: the design run's hair picture (role `hair-picture`: the head and shoulders with the hair
 * the brief describes, shown whole). The body picture and the portrait are drawn bald and are never read for hair, and no sculpt
 * has hair. A design without a hair picture is a bald character: `file` is null and the note says so.
 */
export function hairPicture<T extends { role: string; kind: string }>(designFiles: readonly T[]): { file: T | null; note: string } {
  const file = designFiles.findLast((item) => item.role === 'hair-picture' && item.kind === 'image') ?? null
  return file ? { file, note: 'The design\'s hair picture: the head and shoulders with the hair as the brief describes it.' } : { file: null, note: BALD_NOTE }
}

/** What the engine writes into its `out` folder and where the run keeps each one (domain/files.ts gives their roles). `prep.png` may be missing. */
export const HAIRDECK_FILES: readonly { out: string; path: string; required: boolean }[] = [
  { out: 'hair.glb', path: 'hairdeck/hair.glb', required: true },
  { out: 'hair_with_head.glb', path: 'hairdeck/head.glb', required: true },
  { out: 'chains.json', path: 'hairdeck/chains.json', required: true },
  { out: 'cards.json', path: 'hairdeck/cards.json', required: true },
  { out: 'hair_rig.npz', path: 'hairdeck/hair_rig.npz', required: true },
  { out: 'prep.png', path: 'hairdeck/prep.png', required: false },
]

const finite = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null

/**
 * The engine result's own numbers as the run's (group `hair`), with the seed it drew from, and the one check: at least one card
 * drawn. A number the engine did not give is left out; a card count it did not give counts as none.
 */
export function hairMeasures(result: unknown, seed: number): { metrics: Metric[]; gates: Gate[] } {
  const said = (typeof result === 'object' && result !== null ? (result as { metrics?: unknown }).metrics : null) ?? {}
  const values = typeof said === 'object' && said !== null ? said as Record<string, unknown> : {}
  const metric = (id: string, label: string, value: number | null, unit = ''): Metric[] => value === null ? [] : [{ id, label, value, unit, group: 'hair' }]
  const cards = finite(values.cards)
  const metrics = [
    ...metric('seed', 'Seed', seed),
    ...metric('cards', 'Hair cards', cards),
    ...metric('chains', 'Spring chains', finite(values.chains)),
    ...metric('coloured', 'Coloured', typeof values.coloured === 'boolean' ? Number(values.coloured) : null),
    ...metric('seconds', 'Time on the card', finite(values.seconds), 's'),
    ...metric('vramPeakGb', 'Card memory at its peak', finite(values.vramPeakGb), 'GB'),
  ]
  const gates: Gate[] = [{
    id: 'cards', label: 'Hair cards drawn', ok: (cards ?? 0) >= 1, value: cards ?? 0, limit: 1, unit: '', comparison: '>=',
    hint: 'The hair model drew no hair cards.',
  }]
  return { metrics, gates }
}

/** An input of the rig read from an upstream run by role (server/stages/grow.ts `GrowInput`). */
export type HairInput = { name: string; stage: StageId; role: string; optional?: boolean; unless?: string }

/**
 * What the rig is sent for hair: the hair stage's fitted cards and chains (`hair.cards.glb`, `hair.rig.json`) when its picked run
 * has both, else nothing: the character is then rigged without hair.
 */
export function rigHairInputs(hairFiles: readonly { role: string }[] | null): HairInput[] {
  const has = (role: string) => hairFiles?.some((file) => file.role === role) ?? false
  if (has('hair-fitted') && has('hair-chains')) {
    return [{ name: 'hair.cards.glb', stage: 'hair', role: 'hair-fitted' }, { name: 'hair.rig.json', stage: 'hair', role: 'hair-chains' }]
  }
  return []
}

/** The files of a hair run's own drawing that the fit reads, by the name `grow_hair` reads each under. */
export const HAIR_FIT_FILES: readonly { path: string; name: string }[] = [
  { path: 'hairdeck/hair_rig.npz', name: 'hair_rig.npz' },
  { path: 'hairdeck/head.glb', name: 'head.glb' },
]

/** The inputs of the fit read from upstream runs by role (the skeleton is the one the skin was made from): the bare head the hair goes on. */
export const HAIR_FIT_INPUTS: readonly HairInput[] = [
  { name: 'skin.npz', stage: 'skin', role: 'skin-data' },
  // the fine skin, when the picked skin run has one: the surface the rig draws, so the hair is seated on what is seen
  { name: 'skin.fine.npz', stage: 'skin', role: 'skin-fine', optional: true },
  { name: 'fit.json', stage: 'skeleton', role: 'fit' },
  { name: 'skeleton.json', stage: 'skeleton', role: 'skeleton-data' },
]

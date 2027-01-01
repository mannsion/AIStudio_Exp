import type { LoraChoice, ScriptsSession } from '../../contracts/types'
import { editEngineOf } from '../../domain/defaults'
import { key, Teach } from './handles'

/**
 * The LoRAs Bit can put on a shot: the drawing engine's (picture) and MiniMax H3's (video), as installed, read the way the page
 * reads them. A name from a call is resolved here to the loader name, strength and trigger words a shot keeps (`LoraChoice`).
 */

export type InstalledLora = { name: string; title: string; triggers: string[]; adult?: boolean; task?: string }

/** The strength a LoRA gets when a call gives none, and the range a strength may have. */
export const LORA_STRENGTH = 0.8
export const LORA_RANGE = { min: -4, max: 4 }

/** The task a video LoRA's title says it was made for. */
function taskOf(title: string): string | undefined {
  if (/fl2v|first[\s_-]*(and[\s_-]*)?last|frames?\b/i.test(title)) return 'FL2V (first and last frames)'
  if (/ref2v|references?\b/i.test(title)) return 'Ref2V (references)'
  return undefined
}

/**
 * The engine a shot's picture LoRAs (and the script's adult picture LoRAs) run on: the edit engine, since scene drawings and turned
 * views are edits; the first drawings (fronts and plates) take the user's own drawing engine, model and LoRAs.
 */
export const pictureLoraEngine = (session: Pick<ScriptsSession, 'id' | 'settings'>): string => editEngineOf(session)

/** The installed LoRAs of an image engine (the workspace's adult-content setting already applied). */
export async function installedPictureLoras(engineId: string): Promise<InstalledLora[]> {
  const { imageModelCatalog } = await import('~/server/image-inference/catalog')
  const catalog = await imageModelCatalog(engineId)
  return catalog.loras.map((one) => ({ name: one.name, title: one.title, triggers: one.triggerWords ?? [], adult: one.nsfw }))
}

/** The installed MiniMax H3 LoRAs, the same list the page's pickers read. */
export async function installedVideoLoras(): Promise<InstalledLora[]> {
  const options = await (await import('~/server/video/h3-options')).h3Options()
  return options.loras.map((one) => ({ name: one.name, title: one.title, triggers: one.trigger ?? [], ...one.nsfw !== undefined ? { adult: one.nsfw } : {}, ...taskOf(one.title) ? { task: taskOf(one.title)! } : {} }))
}

const base = (name: string) => key(name.split('/').pop() ?? name).replace(/\.[a-z0-9]+$/, '')

/** How near two names are: a shared word counts, so a misspelt or half-given name still finds its LoRA. */
function nearness(wanted: string, one: InstalledLora): number {
  const words = key(wanted).split(/[^a-z0-9]+/).filter((word) => word.length > 1)
  const text = `${key(one.name)} ${key(one.title)}`
  return words.filter((word) => text.includes(word)).length
}

/** The LoRA a name means: its loader name, file name or title, any case; a Teach naming the closest installed ones when none is. */
export function loraNamed(installed: readonly InstalledLora[], wanted: string, kind: 'picture' | 'video', example: string): InstalledLora {
  const text = key(wanted)
  const found = installed.find((one) => key(one.name) === text) ?? installed.find((one) => base(one.name) === base(wanted)) ?? installed.find((one) => key(one.title) === text)
  if (found) return found
  // a title given short ("B!G BODY" for "B!G BODY – Figure Enhancer | FLUX 3 Klein v1") or a name without its folder: the one it starts
  const starts = installed.filter((one) => text.length >= 3 && (key(one.title).startsWith(text) || base(one.name).startsWith(base(wanted))))
  if (starts.length === 1) return starts[0]!
  // every word of it in one LoRA's name or title, and in no other
  const words = text.split(/[^a-z0-9!]+/).filter((word) => word.length > 1)
  const all = words.length ? installed.filter((one) => words.every((word) => `${key(one.name)} ${key(one.title)}`.includes(word))) : []
  if (all.length === 1) return all[0]!
  const close = installed.map((one) => ({ one, score: nearness(wanted, one) })).filter((one) => one.score > 0).sort((a, b) => b.score - a.score).slice(0, 5).map((one) => `"${one.one.name}"`)
  const fix = kind === 'picture' ? 'loras(kind="picture") lists the installed ones; scout_models(kind="image-lora", engine=...) finds more' : 'loras(kind="video") lists the installed ones; scout_models(kind="lora") finds more'
  throw new Teach(`No installed ${kind} LoRA is called "${wanted}".${close.length ? ` Closest: ${close.join(', ')}.` : installed.length ? '' : ` None is installed.`} ${fix}.`, example)
}

/** A call's LoRA list as the choices a shot keeps. */
export function loraChoices(installed: readonly InstalledLora[], wanted: readonly { name: string; strength?: number }[], kind: 'picture' | 'video', example: string): LoraChoice[] {
  return wanted.map((one) => {
    const found = loraNamed(installed, one.name, kind, example)
    return { name: found.name, strength: one.strength ?? LORA_STRENGTH, ...found.triggers.length ? { triggers: found.triggers } : {}, ...found.adult ? { adult: true } : {} }
  })
}

/** A shot's LoRAs as a short line for the reader: "name 0.8, name 1". */
export const loraWords = (loras: readonly LoraChoice[] | undefined): string[] => (loras ?? []).map((one) => `${one.name} ${one.strength}`)

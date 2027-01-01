import type { WeightroomClient as NativeWeightroomClient } from '../../../../../infrastructure/weightroom/packages/client/mod'
import type { SearchHit } from '../../../../../infrastructure/weightroom/packages/core/src/types'
import { engineRegistry, type Engine, type VideoEngine } from '~/lib/engines'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import type { StoreSearch } from '~/server/image-inference/model-store'
import { ScoutRefusal } from './refusal'
import type { ScoutRole } from './rules'
import type { ScoutLine } from './tools'

/**
 * The model scout on a video engine (MiniMax H3 in Video › Scratch): the engine is its one line (no prompting presets), its
 * files are checkpoints, LoRAs, and the control patch and style embeddings it declares, and the song models of the host's
 * music engine (MiniMax Music 3). This file holds what only a video
 * host needs: the session line, the Hub search without the image task filter, and the notes a page's words earn
 * (which task a checkpoint serves, which a LoRA was made for).
 */

/** Whether the engine runs video (the scout's rules differ: no lines, more roles, no task filter on the Hub). */
export const isVideoEngine = (engine: Engine): engine is VideoEngine => engine.runtime === 'comfyui-video'

/** The scout's roles on a video engine: what a Scratch session loads, as the `role` input takes them (`music`: its music engine's checkpoints, with the host's `music`). */
export const VIDEO_ROLES: readonly ScoutRole[] = ['model', 'lora', 'control', 'embedding', 'music']

/** The session line of a video engine: the engine itself, titled with its label, without prompting lines. */
export function videoScoutLine(context: Pick<ToolsetContext, 'catalog'>, engineId = 'minimax-h3'): ScoutLine {
  const engine = engineRegistry(context.catalog).video.find((item) => item.id === engineId)
  if (!engine) throw new ScoutRefusal(`${engineId} is not a video engine.`)
  return { engine, line: null, lines: [], title: engine.label }
}

/**
 * The Hub search of a video engine. The image search asks the Hub for `text-to-image` models only; a video repo's task is
 * text-to-video, image-to-video or none (LoRAs often have none), so the task is left out and the families, kinds and base
 * model tags narrow the search instead.
 */
export async function searchHubForVideo(client: NativeWeightroomClient, search: StoreSearch, signal?: AbortSignal): Promise<{ hits: SearchHit[]; next: string | null; restarted?: boolean }> {
  const page = await client.search({
    source: 'hf', ...(search.query ? { q: search.query } : {}), family: search.families, kind: search.kinds, nsfw: search.nsfw, limit: search.limit,
    ...(search.cursor ? { cursor: search.cursor } : {}),
  }, signal)
  return { hits: page.hits.slice(0, search.limit), next: page.next, ...(page.restarted ? { restarted: true } : {}) }
}

/** What a page's own words say about the checkpoint or task a file was made for, as short notes for the scout to weigh (never a refusal). */
export function checkpointNotes(role: ScoutRole | null, words: string, familyKnown: boolean): string[] {
  const notes: string[] = []
  const frames = /\b(fl2va|fl2v|flf2v|first[\s_-]*(and[\s_-]*)?last[\s_-]*frame)/i.test(words)
  const references = /\b(ref2va|ref2v|reference[\s_-]*to[\s_-]*video)/i.test(words)
  const turbo = /\b(turbo|distill(ed)?|lightx2v|fasth3|(4|8)[\s_-]*step)/i.test(words)
  const pruned = /\bpruned\b/i.test(words)
  const full = /\b(full|unpruned)[\s_-]*(model|weights|checkpoint|precision|bf16)\b/i.test(words)
  if (role === 'model') {
    if (frames && !references) notes.push('This checkpoint serves the frames task (FL2VA: a shot that starts or ends on a picture); a shot made from references alone (Ref2VA) needs the other checkpoint.')
    else if (references && !frames) notes.push('This checkpoint serves the references task (Ref2VA: a shot made from reference pictures alone); a shot with first or last pictures (FL2VA) needs the other checkpoint.')
    if (turbo) notes.push('It reads as a distilled or few-step checkpoint: run it at its own few steps and without a turbo LoRA on top.')
    return notes
  }
  if (role !== 'lora') return notes
  if (frames && !references) notes.push('The page says it was made for FL2VA: it is meant for shots with first or last pictures and may do little on a references-only (Ref2VA) shot.')
  else if (references && !frames) notes.push('The page says it was made for Ref2VA: it is meant for shots made from references and may do little on a shot with first or last pictures (FL2VA).')
  if (pruned && !full) notes.push('The page says it was made for the pruned checkpoint, which is what the installed modes run.')
  else if (full && !pruned) notes.push('The page says it was made for the full checkpoint; the installed modes run the pruned INT8 models, so check the result before relying on it.')
  if (turbo) notes.push('It reads as a turbo or few-step LoRA: use it with few steps (8 for words and frames, 4 for references and control), and never on top of a turbo mode.')
  if (!familyKnown) notes.push('Weightroom could not match its base model to MiniMax H3; it is not confirmed to load.')
  return notes
}

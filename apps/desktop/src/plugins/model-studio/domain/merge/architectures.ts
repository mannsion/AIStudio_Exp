import type { MergeArchitectureId, MergeComponent } from '../../contracts/merge'

/**
 * What Merge Exp knows about each architecture: its blocks (stable ids, key patterns), the elements inside a block, the bands
 * that group blocks, and the presets that fill a weight matrix. The merge node is architecture-agnostic: it only ever sees
 * the rules compiled from these (`matrix.ts` `compileRules`). Block patterns match the normalized key (`normalizeKey`);
 * `{n}` stands for the index of a repeated block and is filled from the indices the base source really has.
 */

/** Where a block sits in the network; presets and bands work on roles, not on names. */
export type BlockRole = 'input' | 'time' | 'text' | 'early' | 'middle' | 'late' | 'output' | 'other'
/** What an element does, whatever the architecture calls it. */
export type ElementRole = 'attention' | 'mlp' | 'modulation' | 'norm' | 'conv' | 'proj' | 'other'

export type MergeBlockDef = {
  /** `block.{n}` for a repeated block, else the block's own id */
  id: string
  label: string
  /** which elements apply: an element lists the kinds it applies to */
  kind: string
  /** regex source anchored at the start; `{n}` is replaced by the index */
  pattern: string
  /** the repeated blocks the depth curve (ramps, bell) runs over */
  main?: boolean
  /** overrides the role of the band the block sits in */
  role?: BlockRole
}
export type MergeElementDef = {
  id: string
  label: string
  hint: string
  /** regex source searched after the block pattern ('' = catch-all) */
  pattern: string
  /** block kinds the element applies to */
  kinds: string[]
  role: ElementRole
}
export type MergeBand = {
  id: string
  label: string
  role: BlockRole
  /** block definitions (by id) in the band; `from`/`to` bound the index of a repeated block (`to` open when left out) */
  members: { def: string; from?: number; to?: number }[]
}
/** One cell of a matrix, as a preset sees it. */
export type PresetCell = { role: BlockRole; element: ElementRole; kind: string; position: number; main: boolean; band: string }
export type MergePresetDef = {
  id: string
  label: string
  hint: string
  /** architectures it is offered for (null: all) */
  architectures: MergeArchitectureId[] | null
  /** offered for the diffusion model only, or for text encoders and VAEs too */
  models: boolean
  /** the share of the preset's value a cell gets (0..1) */
  fraction: (cell: PresetCell) => number
}

export type MergeArchitecture = {
  id: MergeArchitectureId
  label: string
  /** the image engine that runs test renders (null: none) */
  engine: string | null
  families: string[]
  layout: 'split' | 'checkpoint'
  clipType: string | null
  /** regexes of the layers INT8 ConvRot quantizes for the in-RAM preview (Weightroom's `int8-convrot` recipe) */
  previewLayers: string[] | null
  /** checkpoint layout: the key prefix of each component inside the file */
  prefixes: Record<MergeComponent, string>
  /** prefixes removed to get a component's normalized key */
  strip: Record<MergeComponent, string[]>
  blocks: MergeBlockDef[]
  elements: MergeElementDef[]
  bands: MergeBand[]
}

export type ArchitectureView = {
  architecture: MergeArchitectureId
  component: MergeComponent
  blocks: { id: string; label: string; kind: string; pattern: string; band: string; role: BlockRole; main: boolean; position: number }[]
  elements: { id: string; label: string; hint: string; pattern: string; kinds: string[]; role: ElementRole }[]
  bands: { id: string; label: string; role: BlockRole; blocks: string[] }[]
  /** per block id: the element ids that apply to it (`all` when it has none of its own) */
  applicable: Record<string, string[]>
  presets: { id: string; label: string; hint: string }[]
}

const MODEL_STRIP = ['model.diffusion_model.', 'diffusion_model.']
const SPLIT_STRIP: Record<MergeComponent, string[]> = { model: MODEL_STRIP, text_encoder: [], vae: [] }
const NO_PREFIX: Record<MergeComponent, string> = { model: '', text_encoder: '', vae: '' }

const ALL_ELEMENT = 'all'

const krea2: MergeArchitecture = {
  id: 'krea2',
  label: 'Krea 2',
  engine: 'krea2',
  families: ['krea2'],
  layout: 'split',
  clipType: 'krea2',
  previewLayers: ['^blocks\\.\\d+\\.attn\\.(wq|wk|wv|wo|gate)$', '^blocks\\.\\d+\\.mlp\\.(gate|up|down)$'],
  prefixes: NO_PREFIX,
  strip: SPLIT_STRIP,
  blocks: [
    { id: 'first', label: 'Input', kind: 'first', pattern: '^first\\.' },
    { id: 'tmlp', label: 'Time MLP', kind: 'time', pattern: '^tmlp\\.' },
    { id: 'tproj', label: 'Time projection', kind: 'time', pattern: '^tproj\\.' },
    { id: 'txtmlp', label: 'Text in', kind: 'text-in', pattern: '^txtmlp\\.' },
    { id: 'txt.layer.{n}', label: 'Text fusion {n}', kind: 'text', pattern: '^txtfusion\\.layerwise_blocks\\.{n}\\.' },
    { id: 'txt.projector', label: 'Text layer mix', kind: 'text-mix', pattern: '^txtfusion\\.projector\\.' },
    { id: 'txt.refiner.{n}', label: 'Text refiner {n}', kind: 'text', pattern: '^txtfusion\\.refiner_blocks\\.{n}\\.' },
    { id: 'block.{n}', label: 'Block {n}', kind: 'block', pattern: '^blocks\\.{n}\\.', main: true },
    { id: 'last', label: 'Output', kind: 'last', pattern: '^last\\.' },
  ],
  elements: [
    { id: 'attn_qk', label: 'Attention · where it looks', pattern: 'attn\\.(?:wq|wk|qknorm)\\.', kinds: ['block', 'text'], role: 'attention', hint: 'Query, key and their norms: decide what each token looks at. Usually layout and composition.' },
    { id: 'attn_v', label: 'Attention · what it carries', pattern: 'attn\\.wv\\.', kinds: ['block', 'text'], role: 'attention', hint: 'Value projection: the content attention moves around. Often subject detail and texture.' },
    { id: 'attn_out', label: 'Attention · output', pattern: 'attn\\.(?:wo|gate)\\.', kinds: ['block', 'text'], role: 'attention', hint: 'Output projection and gate: how attention is written back into the stream.' },
    { id: 'mlp', label: 'Feed-forward', pattern: 'mlp\\.', kinds: ['block', 'text'], role: 'mlp', hint: 'Per-token knowledge and fine detail. Often where style and texture live.' },
    { id: 'mod', label: 'Modulation', pattern: 'mod\\.', kinds: ['block'], role: 'modulation', hint: 'Scales and shifts the block by time and condition. Often lighting, contrast and mood.' },
    { id: 'norm', label: 'Norms', pattern: '(?:prenorm|postnorm)\\.', kinds: ['block', 'text'], role: 'norm', hint: 'Small norm scales. Usually best left alone or kept with the base.' },
  ],
  bands: [
    { id: 'input', label: 'Input', role: 'input', members: [{ def: 'first' }] },
    { id: 'time', label: 'Time', role: 'time', members: [{ def: 'tmlp' }, { def: 'tproj' }] },
    { id: 'text', label: 'Text', role: 'text', members: [{ def: 'txtmlp' }, { def: 'txt.layer.{n}' }, { def: 'txt.projector' }, { def: 'txt.refiner.{n}' }] },
    { id: 'early', label: 'Early', role: 'early', members: [{ def: 'block.{n}', from: 0, to: 9 }] },
    { id: 'middle', label: 'Middle', role: 'middle', members: [{ def: 'block.{n}', from: 10, to: 18 }] },
    { id: 'late', label: 'Late', role: 'late', members: [{ def: 'block.{n}', from: 19 }] },
    { id: 'output', label: 'Output', role: 'output', members: [{ def: 'last' }] },
  ],
}

const qwen: MergeArchitecture = {
  id: 'qwen-image-2.1',
  label: 'Qwen-Image 2.1',
  engine: 'qwen-image',
  families: ['qwen-image-2.1'],
  layout: 'split',
  clipType: 'qwen_image',
  previewLayers: ['^transformer_blocks\\.\\d+\\.attn\\.(to_q|to_k|to_v|to_out\\.0)$', '^transformer_blocks\\.\\d+\\.img_mlp\\.(gate_up|out)$'],
  prefixes: NO_PREFIX,
  strip: SPLIT_STRIP,
  blocks: [
    { id: 'img_in', label: 'Image in', kind: 'in', pattern: '^img_in\\.' },
    { id: 'txt_in', label: 'Text in', kind: 'in', pattern: '^txt_in\\.', role: 'text' },
    { id: 'time', label: 'Time embedding', kind: 'in', pattern: '^time_text_embed\\.', role: 'time' },
    { id: 'modulation', label: 'Modulation (global)', kind: 'in', pattern: '^modulation\\.', role: 'time' },
    { id: 'block.{n}', label: 'Block {n}', kind: 'block', pattern: '^transformer_blocks\\.{n}\\.', main: true },
    { id: 'norm_out', label: 'Output norm', kind: 'out', pattern: '^norm_out\\.' },
    { id: 'proj_out', label: 'Output projection', kind: 'out', pattern: '^proj_out\\.' },
  ],
  elements: [
    { id: 'attn_qk', label: 'Attention · where it looks', pattern: 'attn\\.(?:to_q|to_k|norm_q|norm_k)\\.', kinds: ['block'], role: 'attention', hint: 'Query, key and their norms: what each token looks at. Usually layout and composition.' },
    { id: 'attn_v', label: 'Attention · what it carries', pattern: 'attn\\.to_v\\.', kinds: ['block'], role: 'attention', hint: 'Value projection: the content attention moves around. Often subject detail.' },
    { id: 'attn_out', label: 'Attention · output', pattern: 'attn\\.to_out\\.', kinds: ['block'], role: 'attention', hint: 'Output projection: how attention is written back.' },
    { id: 'mlp', label: 'Feed-forward', pattern: 'img_mlp\\.', kinds: ['block'], role: 'mlp', hint: 'Image feed-forward: knowledge and fine detail. Often style and texture.' },
  ],
  bands: [
    { id: 'input', label: 'Input', role: 'input', members: [{ def: 'img_in' }, { def: 'txt_in' }, { def: 'time' }, { def: 'modulation' }] },
    { id: 'early', label: 'Early', role: 'early', members: [{ def: 'block.{n}', from: 0, to: 10 }] },
    { id: 'middle', label: 'Middle', role: 'middle', members: [{ def: 'block.{n}', from: 11, to: 21 }] },
    { id: 'late', label: 'Late', role: 'late', members: [{ def: 'block.{n}', from: 22 }] },
    { id: 'output', label: 'Output', role: 'output', members: [{ def: 'norm_out' }, { def: 'proj_out' }] },
  ],
}

const flux: MergeArchitecture = {
  id: 'flux1',
  label: 'FLUX.1',
  engine: 'flux1-dev',
  families: ['flux1', 'flux1-dev', 'flux1-krea', 'flux1-schnell', 'flux1-kontext'],
  layout: 'split',
  clipType: 'flux',
  previewLayers: null,
  prefixes: NO_PREFIX,
  strip: SPLIT_STRIP,
  blocks: [
    { id: 'img_in', label: 'Image in', kind: 'in', pattern: '^img_in\\.' },
    { id: 'time_in', label: 'Time in', kind: 'in', pattern: '^time_in\\.', role: 'time' },
    { id: 'guidance_in', label: 'Guidance in', kind: 'in', pattern: '^guidance_in\\.', role: 'time' },
    { id: 'vector_in', label: 'Vector in', kind: 'in', pattern: '^vector_in\\.', role: 'time' },
    { id: 'txt_in', label: 'Text in', kind: 'in', pattern: '^txt_in\\.', role: 'text' },
    { id: 'double.{n}', label: 'Double {n}', kind: 'double', pattern: '^double_blocks\\.{n}\\.', main: true },
    { id: 'single.{n}', label: 'Single {n}', kind: 'single', pattern: '^single_blocks\\.{n}\\.', main: true },
    { id: 'final', label: 'Final layer', kind: 'out', pattern: '^final_layer\\.' },
  ],
  elements: [
    { id: 'img_attn', label: 'Image attention', pattern: 'img_attn\\.', kinds: ['double'], role: 'attention', hint: 'Attention of the image stream in a double block.' },
    { id: 'txt_attn', label: 'Text attention', pattern: 'txt_attn\\.', kinds: ['double'], role: 'attention', hint: 'Attention of the text stream in a double block.' },
    { id: 'img_mlp', label: 'Image feed-forward', pattern: 'img_mlp\\.', kinds: ['double'], role: 'mlp', hint: 'Image-stream feed-forward: detail and texture, usually.' },
    { id: 'txt_mlp', label: 'Text feed-forward', pattern: 'txt_mlp\\.', kinds: ['double'], role: 'mlp', hint: 'Text-stream feed-forward.' },
    { id: 'img_mod', label: 'Image modulation', pattern: 'img_mod\\.', kinds: ['double'], role: 'modulation', hint: 'Time and guidance modulation of the image stream.' },
    { id: 'txt_mod', label: 'Text modulation', pattern: 'txt_mod\\.', kinds: ['double'], role: 'modulation', hint: 'Time and guidance modulation of the text stream.' },
    { id: 'linear1', label: 'Linear 1 (attention + MLP in)', pattern: 'linear1\\.', kinds: ['single'], role: 'attention', hint: 'Fused attention input and feed-forward input of a single block.' },
    { id: 'linear2', label: 'Linear 2 (out)', pattern: 'linear2\\.', kinds: ['single'], role: 'mlp', hint: 'Fused output projection of a single block.' },
    { id: 'mod', label: 'Modulation', pattern: 'modulation\\.', kinds: ['single'], role: 'modulation', hint: 'Time and guidance modulation of a single block.' },
    { id: 'norm', label: 'Norms', pattern: 'norm\\.', kinds: ['single'], role: 'norm', hint: 'Query and key norms of a single block. Usually best left alone.' },
  ],
  bands: [
    { id: 'input', label: 'Input', role: 'input', members: [{ def: 'img_in' }, { def: 'time_in' }, { def: 'guidance_in' }, { def: 'vector_in' }, { def: 'txt_in' }] },
    { id: 'double', label: 'Double', role: 'early', members: [{ def: 'double.{n}' }] },
    { id: 'single_early', label: 'Single early', role: 'middle', members: [{ def: 'single.{n}', from: 0, to: 18 }] },
    { id: 'single_late', label: 'Single late', role: 'late', members: [{ def: 'single.{n}', from: 19 }] },
    { id: 'output', label: 'Output', role: 'output', members: [{ def: 'final' }] },
  ],
}

const flux3Klein: MergeArchitecture = {
  id: 'flux3-klein',
  label: 'FLUX 3 Klein',
  engine: 'flux3-klein',
  families: ['flux3-klein'],
  layout: 'split',
  clipType: 'flux3',
  previewLayers: ['^(?:content_mode_blocks\\.(?:image|image_cond)|txt_mode_blocks|single_blocks)\\.\\d+\\.(?:qkv|attn_out|mlp_in|mlp_out)$'],
  prefixes: NO_PREFIX,
  strip: SPLIT_STRIP,
  blocks: [
    { id: 'emb_in', label: 'Image in', kind: 'in', pattern: '^emb_in\\.' },
    { id: 'time_in', label: 'Time in', kind: 'time', pattern: '^time_in\\.', role: 'time' },
    { id: 'ref_time_in', label: 'Reference time in', kind: 'time', pattern: '^ref_time_in\\.', role: 'time' },
    { id: 'txt_in', label: 'Text in', kind: 'text', pattern: '^txt_in\\.', role: 'text' },
    { id: 'early_mod', label: 'Early modulation', kind: 'mod', pattern: '^early_stream_modulations\\.', role: 'time' },
    { id: 'single_mod', label: 'Single modulation', kind: 'mod', pattern: '^single_stream_modulations\\.', role: 'time' },
    { id: 'content.image.{n}', label: 'Image stream {n}', kind: 'double', pattern: '^content_mode_blocks\\.image\\.{n}\\.', main: true },
    { id: 'content.cond.{n}', label: 'Image condition stream {n}', kind: 'double', pattern: '^content_mode_blocks\\.image_cond\\.{n}\\.', main: true },
    { id: 'content.txt.{n}', label: 'Text stream {n}', kind: 'double', pattern: '^txt_mode_blocks\\.{n}\\.', main: true },
    { id: 'single.{n}', label: 'Single {n}', kind: 'single', pattern: '^single_blocks\\.{n}\\.', main: true },
    { id: 'final', label: 'Final layer', kind: 'out', pattern: '^final_layer\\.' },
  ],
  elements: [
    { id: 'attn_qkv', label: 'Attention · query, key, value', pattern: 'qkv\\.', kinds: ['double', 'single'], role: 'attention', hint: 'Fused query, key and value projection: what each token looks at and the content it carries.' },
    { id: 'attn_out', label: 'Attention · output', pattern: 'attn_out\\.', kinds: ['double', 'single'], role: 'attention', hint: 'Output projection: how attention is written back into the stream.' },
    { id: 'mlp', label: 'Feed-forward', pattern: 'mlp_(?:in|out)\\.', kinds: ['double', 'single'], role: 'mlp', hint: 'Per-token knowledge and fine detail. Often style and texture.' },
    { id: 'norm', label: 'Norms', pattern: 'norm\\.', kinds: ['double', 'single'], role: 'norm', hint: 'Query and key norm scales. Usually best left alone.' },
    { id: 'mod', label: 'Modulation', pattern: 'lin\\.', kinds: ['mod'], role: 'modulation', hint: 'Time modulation of the image, image condition and text streams. Often lighting, contrast and mood.' },
  ],
  bands: [
    { id: 'input', label: 'Input', role: 'input', members: [{ def: 'emb_in' }, { def: 'txt_in' }, { def: 'time_in' }, { def: 'ref_time_in' }] },
    { id: 'modulation', label: 'Modulation', role: 'time', members: [{ def: 'early_mod' }, { def: 'single_mod' }] },
    { id: 'content', label: 'Content streams', role: 'early', members: [{ def: 'content.image.{n}' }, { def: 'content.cond.{n}' }, { def: 'content.txt.{n}' }] },
    { id: 'single_early', label: 'Single early', role: 'middle', members: [{ def: 'single.{n}', from: 0, to: 13 }] },
    { id: 'single_late', label: 'Single late', role: 'late', members: [{ def: 'single.{n}', from: 14 }] },
    { id: 'output', label: 'Output', role: 'output', members: [{ def: 'final' }] },
  ],
}

const sdxl: MergeArchitecture = {
  id: 'sdxl',
  label: 'SDXL',
  engine: 'sdxl',
  families: ['sdxl', 'illustrious', 'noobai', 'pony'],
  layout: 'checkpoint',
  clipType: null,
  previewLayers: null,
  prefixes: { model: 'model.diffusion_model.', text_encoder: 'conditioner.', vae: 'first_stage_model.' },
  strip: { model: ['model.diffusion_model.'], text_encoder: ['conditioner.'], vae: ['first_stage_model.'] },
  blocks: [
    { id: 'time_embed', label: 'Time embed', kind: 'embed', pattern: '^time_embed\\.', role: 'time' },
    { id: 'label_emb', label: 'Label embed', kind: 'embed', pattern: '^label_emb\\.', role: 'time' },
    { id: 'in.{n}', label: 'In {n}', kind: 'in', pattern: '^input_blocks\\.{n}\\.', main: true },
    { id: 'mid', label: 'Mid', kind: 'mid', pattern: '^middle_block\\.', main: true },
    { id: 'out.{n}', label: 'Out {n}', kind: 'out', pattern: '^output_blocks\\.{n}\\.', main: true },
    { id: 'out', label: 'Final out', kind: 'final', pattern: '^out\\.', role: 'output' },
  ],
  elements: [
    { id: 'attn1', label: 'Self-attention', pattern: '\\.attn1\\.', kinds: ['in', 'mid', 'out'], role: 'attention', hint: 'Image tokens looking at each other. Usually layout and coherence.' },
    { id: 'attn2', label: 'Cross-attention: text', pattern: '\\.attn2\\.', kinds: ['in', 'mid', 'out'], role: 'attention', hint: 'Where the prompt reaches the image. Usually how well it follows words and concepts.' },
    { id: 'ff', label: 'Feed-forward', pattern: '\\.ff\\.', kinds: ['in', 'mid', 'out'], role: 'mlp', hint: 'Transformer feed-forward: often texture and style.' },
    { id: 'resnet', label: 'Convolution (resnet)', pattern: '(?:in_layers|out_layers|emb_layers|skip_connection)', kinds: ['in', 'mid', 'out'], role: 'conv', hint: 'Convolution layers: local shapes, color and contrast, usually.' },
    { id: 'proj', label: 'Projections', pattern: 'proj_(?:in|out)', kinds: ['in', 'mid', 'out'], role: 'proj', hint: 'Projections in and out of each attention stage.' },
    { id: 'norm', label: 'Norms', pattern: 'norm', kinds: ['in', 'mid', 'out'], role: 'norm', hint: 'Layer norms inside the attention stages. Usually best left alone.' },
    { id: 'other', label: 'Everything else', pattern: '', kinds: ['in', 'mid', 'out'], role: 'other', hint: 'Whatever the other rows do not cover, including down and upsamplers.' },
  ],
  bands: [
    { id: 'in', label: 'In', role: 'early', members: [{ def: 'in.{n}' }] },
    { id: 'mid', label: 'Mid', role: 'middle', members: [{ def: 'mid' }] },
    { id: 'out', label: 'Out', role: 'late', members: [{ def: 'out.{n}' }] },
    { id: 'other', label: 'Other', role: 'other', members: [{ def: 'time_embed' }, { def: 'label_emb' }, { def: 'out' }] },
  ],
}

const generic: MergeArchitecture = {
  id: 'generic',
  label: 'Other architecture',
  engine: null,
  families: [],
  layout: 'split',
  clipType: null,
  previewLayers: null,
  prefixes: NO_PREFIX,
  strip: SPLIT_STRIP,
  blocks: [],
  elements: [],
  bands: [],
}

export const MERGE_ARCHITECTURES: Record<MergeArchitectureId, MergeArchitecture> = {
  'krea2': krea2, 'qwen-image-2.1': qwen, 'flux1': flux, 'flux3-klein': flux3Klein, 'sdxl': sdxl, 'generic': generic,
}

/** The architecture a Weightroom family belongs to, walking up its parents; unknown families are `generic`. */
export function architectureForFamily(family: string | null, parents: (family: string) => string | null): MergeArchitectureId {
  const seen = new Set<string>()
  let current = family
  while (current && !seen.has(current)) {
    seen.add(current)
    for (const architecture of Object.values(MERGE_ARCHITECTURES)) if (architecture.families.includes(current)) return architecture.id
    current = parents(current)
  }
  return 'generic'
}

/** The prefixes removed from a component's keys. */
export const componentStrip = (architecture: MergeArchitectureId, component: MergeComponent): string[] => MERGE_ARCHITECTURES[architecture].strip[component]

/** A key without the first matching prefix of `strip`. */
export function normalizeKey(name: string, strip: readonly string[]): string {
  for (const prefix of strip) if (prefix && name.startsWith(prefix)) return name.slice(prefix.length)
  return name
}

const escapeRegex = (value: string) => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

// ---- discovery -----------------------------------------------------------------------------------------------------------

type Item = { id: string; label: string; kind: string; pattern: string; main: boolean; role: BlockRole; band: string; index: number | null; path: string | null }

/** Blocks found from key names alone: repeated modules (`<path>.{n}`, three or more) and the regions around them. */
function genericIds(keys: readonly string[]): string[] {
  const paths = new Map<string, Set<number>>()
  const split = keys.map((key) => key.split('.'))
  for (const segments of split) {
    for (let i = 1; i <= segments.length - 2; i++) {
      if (!/^\d+$/.test(segments[i])) continue
      const path = segments.slice(0, i).join('.')
      let set = paths.get(path)
      if (!set) paths.set(path, (set = new Set()))
      set.add(Number(segments[i]))
    }
  }
  const valid = new Map([...paths].filter(([, set]) => set.size >= 3).map(([path, set]) => [path, set.size]))
  type Found = { id: string; path: string | null; index: number; seen: number }
  const found = new Map<string, Found>()
  const groupSeen = new Map<string, number>()
  split.forEach((segments, order) => {
    let best: { path: string; index: number; size: number } | null = null
    for (let i = 1; i <= segments.length - 2; i++) {
      if (!/^\d+$/.test(segments[i])) continue
      const path = segments.slice(0, i).join('.')
      const size = valid.get(path)
      if (size && (!best || size > best.size)) best = { path, index: Number(segments[i]), size }
    }
    let entry: Found
    if (best) {
      if (!groupSeen.has(best.path)) groupSeen.set(best.path, order)
      entry = { id: `${best.path}.${best.index}`, path: best.path, index: best.index, seen: order }
    } else {
      const id = segments.length === 1 ? segments[0] : segments.slice(0, Math.min(2, segments.length - 1)).join('.')
      entry = { id, path: null, index: 0, seen: order }
    }
    if (!found.has(entry.id)) found.set(entry.id, entry)
  })
  return [...found.values()]
    .sort((a, b) => {
      const sa = a.path === null ? a.seen : groupSeen.get(a.path)!
      const sb = b.path === null ? b.seen : groupSeen.get(b.path)!
      return sa - sb || a.index - b.index
    })
    .map((entry) => entry.id)
}

/** The block ids present in a tensor list, in display order. Raw names are fine: the component's prefixes are removed first. */
export function discoverBlocks(architecture: MergeArchitectureId, component: MergeComponent, tensorNames: readonly string[]): string[] {
  const strip = componentStrip(architecture, component)
  const keys = tensorNames.map((name) => normalizeKey(name, strip)).filter((key) => key && key !== 'scaled_fp8')
  const spec = MERGE_ARCHITECTURES[architecture]
  if (architecture === 'generic' || component !== 'model') return genericIds(keys)
  const ids: string[] = []
  for (const def of spec.blocks) {
    if (def.id.endsWith('{n}')) {
      const stem = def.id.slice(0, -3)
      const matcher = new RegExp(def.pattern.replace('{n}', '(\\d+)'))
      const indices = new Set<number>()
      for (const key of keys) {
        const found = matcher.exec(key)
        if (found) indices.add(Number(found[1]))
      }
      for (const n of [...indices].sort((a, b) => a - b)) ids.push(`${stem}${n}`)
    } else {
      const matcher = new RegExp(def.pattern)
      if (keys.some((key) => matcher.test(key))) ids.push(def.id)
    }
  }
  return ids
}

// ---- presets -------------------------------------------------------------------------------------------------------------

const bell = (position: number) => Math.exp(-((position - 0.5) ** 2) / (2 * 0.18 ** 2))
const inRoles = (cell: PresetCell, ...roles: BlockRole[]) => roles.includes(cell.role)
const ALL_ARCH: MergeArchitectureId[] | null = null

export const MERGE_PRESETS: MergePresetDef[] = [
  { id: 'flat', label: 'Flat', hint: 'The same value everywhere.', architectures: ALL_ARCH, models: false, fraction: () => 1 },
  { id: 'ramp_in', label: 'Ramp in', hint: 'Early blocks 0, rising to the full value in the late blocks. Usually keeps A\'s composition and takes B\'s finish.', architectures: ALL_ARCH, models: false, fraction: (c) => c.position },
  { id: 'ramp_out', label: 'Ramp out', hint: 'Full value in the early blocks, falling to 0 in the late ones. Usually takes B\'s composition and keeps A\'s finish.', architectures: ALL_ARCH, models: false, fraction: (c) => 1 - c.position },
  { id: 'middle', label: 'Middle', hint: 'A bell with its peak in the middle blocks; the ends stay with A.', architectures: ALL_ARCH, models: false, fraction: (c) => (c.main ? bell(c.position) : 0) },
  { id: 'composition', label: 'Composition', hint: 'Early blocks and the input only. Often decides layout, pose and framing.', architectures: ALL_ARCH, models: true, fraction: (c) => (inRoles(c, 'input', 'early') ? 1 : 0) },
  { id: 'style', label: 'Style', hint: 'Late blocks and the output only. Often decides finish, texture and color.', architectures: ALL_ARCH, models: true, fraction: (c) => (inRoles(c, 'late', 'output') ? 1 : 0) },
  { id: 'text', label: 'Text', hint: 'Only the blocks that read the prompt. Often changes how words are understood.', architectures: ['krea2', 'qwen-image-2.1', 'flux1'], models: true, fraction: (c) => (c.role === 'text' ? 1 : 0) },
  { id: 'detail', label: 'Detail', hint: 'Feed-forward weights in the middle and late blocks. Often fine texture and sharpness.', architectures: ['krea2', 'qwen-image-2.1', 'flux1', 'sdxl'], models: true, fraction: (c) => (c.element === 'mlp' && inRoles(c, 'middle', 'late') ? 1 : 0) },
  { id: 'lighting', label: 'Lighting', hint: 'Modulation weights and the time blocks. Often light, contrast and mood.', architectures: ['krea2', 'flux1'], models: true, fraction: (c) => (c.element === 'modulation' || c.role === 'time' ? 1 : 0) },
  { id: 'knowledge', label: 'Knowledge', hint: 'Feed-forward weights everywhere, attention left alone. Often what the model knows, not how it composes.', architectures: ['krea2', 'qwen-image-2.1', 'flux1', 'sdxl'], models: true, fraction: (c) => (c.element === 'mlp' ? 1 : 0) },
  { id: 'in_only', label: 'In only', hint: 'Only the input (down) blocks.', architectures: ['sdxl'], models: true, fraction: (c) => (c.role === 'early' ? 1 : 0) },
  { id: 'mid_only', label: 'Mid only', hint: 'Only the middle block.', architectures: ['sdxl'], models: true, fraction: (c) => (c.role === 'middle' ? 1 : 0) },
  { id: 'out_only', label: 'Out only', hint: 'Only the output (up) blocks.', architectures: ['sdxl'], models: true, fraction: (c) => (c.role === 'late' ? 1 : 0) },
  { id: 'grad_v', label: 'Gradient V', hint: 'High at both ends, 0 in the middle (SuperMerger-style).', architectures: ['sdxl'], models: true, fraction: (c) => Math.abs(2 * c.position - 1) },
  { id: 'grad_a', label: 'Gradient A', hint: 'Peak in the middle, 0 at both ends (SuperMerger-style).', architectures: ['sdxl'], models: true, fraction: (c) => 1 - Math.abs(2 * c.position - 1) },
]

/** The share (0..1) of a preset's value a cell gets; null for an unknown preset. */
export function presetFraction(presetId: string, cell: PresetCell): number | null {
  const preset = MERGE_PRESETS.find((item) => item.id === presetId)
  return preset ? Math.min(1, Math.max(0, preset.fraction(cell))) : null
}

// ---- views ---------------------------------------------------------------------------------------------------------------

function knownItems(spec: MergeArchitecture, ids: readonly string[]): Item[] {
  const items: Item[] = []
  const present = new Set(ids)
  const bandOf = (def: MergeBlockDef, n: number | null) =>
    spec.bands.find((band) => band.members.some((member) => member.def === def.id && (n === null || ((member.from === undefined || n >= member.from) && (member.to === undefined || n <= member.to)))))
  const push = (def: MergeBlockDef, n: number | null) => {
    const band = bandOf(def, n)
    const fill = (text: string) => (n === null ? text : text.replace('{n}', String(n)))
    items.push({
      id: fill(def.id), label: fill(def.label), kind: def.kind, pattern: fill(def.pattern), main: Boolean(def.main), role: def.role ?? band?.role ?? 'other',
      band: band?.id ?? 'other', index: n, path: null,
    })
  }
  for (const def of spec.blocks) {
    if (def.id.endsWith('{n}')) {
      const stem = def.id.slice(0, -3)
      const indices = new Set<number>()
      for (const id of ids) if (id.startsWith(stem) && /^\d+$/.test(id.slice(stem.length))) indices.add(Number(id.slice(stem.length)))
      for (const n of [...indices].sort((a, b) => a - b)) push(def, n)
    } else if (present.has(def.id)) push(def, null)
  }
  return items
}

function discoveredItems(ids: readonly string[]): { items: Item[]; bands: MergeBand[] } {
  const parsed = ids.map((id) => {
    const found = /^(.+)\.(\d+)$/.exec(id)
    return found ? { id, path: found[1], index: Number(found[2]) } : { id, path: null as string | null, index: 0 }
  })
  const counts = new Map<string, number>()
  for (const entry of parsed) if (entry.path !== null) counts.set(entry.path, (counts.get(entry.path) ?? 0) + 1)
  const firstGroup = parsed.findIndex((entry) => entry.path !== null)
  const rank = new Map<string, number>()
  const seen = new Map<string, number>()
  const roleOf = (entry: (typeof parsed)[number], order: number): BlockRole => {
    if (entry.path === null) return firstGroup < 0 ? 'other' : order < firstGroup ? 'input' : 'output'
    const slot = rank.get(entry.id) ?? 0
    const size = counts.get(entry.path)!
    const third = Math.min(2, Math.floor((3 * slot) / size))
    return third === 0 ? 'early' : third === 1 ? 'middle' : 'late'
  }
  for (const entry of parsed) if (entry.path !== null) { const at = seen.get(entry.path) ?? 0; rank.set(entry.id, at); seen.set(entry.path, at + 1) }
  const items = parsed.map((entry, order): Item => {
    const role = roleOf(entry, order)
    const text = entry.path === null ? entry.id : `${entry.path.replace(/\./g, ' ')} ${entry.index}`
    return {
      id: entry.id, label: text, kind: entry.path === null ? 'region' : 'group', main: entry.path !== null, role, band: role === 'other' ? 'all' : role,
      pattern: entry.path === null ? `^${escapeRegex(entry.id)}(?:\\.|$)` : `^${escapeRegex(entry.path)}\\.${entry.index}\\.`,
      index: entry.path === null ? null : entry.index, path: entry.path,
    }
  })
  const labels: Record<string, [string, BlockRole]> = {
    input: ['Input', 'input'], early: ['Early', 'early'], middle: ['Middle', 'middle'], late: ['Late', 'late'], output: ['Output', 'output'], all: ['All', 'other'],
  }
  const bands: MergeBand[] = Object.entries(labels)
    .filter(([id]) => items.some((item) => item.band === id))
    .map(([id, [label, role]]) => ({ id, label, role, members: [] }))
  return { items, bands }
}

/** What an editor shows for one component: its blocks, elements, bands, the elements each block takes and the presets on offer. */
export function architectureView(architecture: MergeArchitectureId, component: MergeComponent, blockIds: readonly string[]): ArchitectureView {
  const spec = MERGE_ARCHITECTURES[architecture]
  const known = architecture !== 'generic' && component === 'model'
  let items: Item[]
  let bandDefs: { id: string; label: string; role: BlockRole }[]
  if (known) {
    items = knownItems(spec, blockIds)
    bandDefs = spec.bands.map(({ id, label, role }) => ({ id, label, role }))
    if (items.some((item) => item.band === 'other') && !bandDefs.some((band) => band.id === 'other')) bandDefs.push({ id: 'other', label: 'Other', role: 'other' })
  } else {
    const found = discoveredItems(blockIds)
    items = found.items
    bandDefs = found.bands.map(({ id, label, role }) => ({ id, label, role }))
  }
  const main = items.filter((item) => item.main)
  const firstMain = items.findIndex((item) => item.main)
  const positions = items.map((item, at) => {
    if (main.length === 0) return 0.5
    if (item.main) return main.length === 1 ? 0.5 : main.indexOf(item) / (main.length - 1)
    return at < firstMain ? 0 : 1
  })
  const kindsPresent = new Set(items.map((item) => item.kind))
  const defs = known ? spec.elements.filter((element) => element.kinds.some((kind) => kindsPresent.has(kind))) : []
  const applicable: Record<string, string[]> = {}
  const bare = new Set<string>()
  for (const item of items) {
    const own = defs.filter((element) => element.kinds.includes(item.kind)).map((element) => element.id)
    if (own.length) applicable[item.id] = own
    else { applicable[item.id] = [ALL_ELEMENT]; bare.add(item.kind) }
  }
  const elements: ArchitectureView['elements'] = defs.map(({ id, label, hint, pattern, kinds, role }) => ({ id, label, hint, pattern, kinds: kinds.filter((kind) => kindsPresent.has(kind)), role }))
  if (bare.size) elements.push({ id: ALL_ELEMENT, label: 'Whole block', hint: 'Every weight of the block as one.', pattern: '', kinds: [...bare], role: 'other' })
  const blocks = items.map((item, at) => ({
    id: item.id, label: item.label, kind: item.kind, pattern: item.pattern, band: item.band, role: item.role, main: item.main, position: positions[at],
  }))
  const bands = bandDefs
    .map((band) => ({ id: band.id, label: band.label, role: band.role, blocks: blocks.filter((block) => block.band === band.id).map((block) => block.id) }))
    .filter((band) => band.blocks.length > 0)
  const presets = MERGE_PRESETS
    .filter((preset) => (preset.architectures === null || preset.architectures.includes(architecture)) && (component === 'model' || !preset.models))
    .map(({ id, label, hint }) => ({ id, label, hint }))
  return { architecture, component, blocks, elements, bands, applicable, presets }
}

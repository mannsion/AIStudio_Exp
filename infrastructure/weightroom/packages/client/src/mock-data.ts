/**
 * Fixture data for `createMockClient`. Realistic enough to exercise every UI component
 * (search hits from both sources, a detail with versions/images, library records across
 * kinds incl. LoRA/LyCORIS/checkpoint/diffusion-model/llm, running and finished jobs, a
 * target plan, views) without a running server. Media URLs point at a public placeholder
 * image service so thumbnails render with no backend at all.
 */
import type {
  ComfyEntry, Health, ModelPage, ModelView, SearchPage, StorageRecord, Taxonomy, ViewStatus,
} from '../../server/src/contract.ts'
import type {
  CivitaiSearchHit, Family, HfSearchHit, Job, KindInfo, ModelDetail, ModelRecord, ModelSummary, RemoteImage, SearchHit, Target, TargetPlan, ViewLink,
} from '../../core/src/types.ts'
import { sizesFor } from '../../core/src/sizes.ts'
import { samplingFor } from '../../core/src/sampling.ts'
import { nsfwVerdict } from '../../core/src/nsfw.ts'

/** Deterministic fake hash — fixtures only, never a real digest. */
export function fakeHash(seed: string): string {
  let h = 2166136261
  for (let i = 0; i < seed.length; i++) {
    h = (h ^ seed.charCodeAt(i)) >>> 0
    h = Math.imul(h, 16777619) >>> 0
  }
  let out = ''
  let x = h
  while (out.length < 64) {
    x = (Math.imul(x, 1103515245) + 12345) >>> 0
    out += x.toString(16).padStart(8, '0')
  }
  return out.slice(0, 64)
}

function picsum(seed: string, width = 512, height = 512): string {
  return `https://picsum.photos/seed/${encodeURIComponent(seed)}/${width}/${height}`
}

function image(seed: string, nsfwLevel = 1, width = 512, height = 768): RemoteImage {
  return { url: picsum(seed, width, height), width, height, nsfwLevel, kind: 'image' }
}

export const kinds: KindInfo[] = [
  { id: 'checkpoint', label: 'Checkpoint', comfyFolder: 'checkpoints' },
  { id: 'diffusion-model', label: 'Diffusion model', comfyFolder: 'diffusion_models' },
  { id: 'lora', label: 'LoRA', comfyFolder: 'loras' },
  { id: 'vae', label: 'VAE', comfyFolder: 'vae' },
  { id: 'text-encoder', label: 'Text encoder', comfyFolder: 'text_encoders' },
  { id: 'clip-vision', label: 'CLIP vision', comfyFolder: 'clip_vision' },
  { id: 'controlnet', label: 'ControlNet', comfyFolder: 'controlnet' },
  { id: 'embedding', label: 'Embedding', comfyFolder: 'embeddings' },
  { id: 'upscaler', label: 'Upscaler', comfyFolder: 'upscale_models' },
  { id: 'ipadapter', label: 'IP-Adapter', comfyFolder: 'ipadapter' },
  { id: 'detector', label: 'Detector', comfyFolder: 'detection' },
  { id: 'llm', label: 'LLM', comfyFolder: null },
  { id: 'llm-projector', label: 'LLM projector', comfyFolder: null },
  { id: 'other', label: 'Other', comfyFolder: null },
]

export const families: Family[] = [
  { id: 'sdxl', label: 'SDXL', modality: 'image', aliases: { civitaiBaseModel: ['SDXL 1.0'] } },
  { id: 'illustrious', label: 'Illustrious XL', parent: 'sdxl', modality: 'image', aliases: { civitaiBaseModel: ['Illustrious'], pathHints: ['illustrious'] } },
  { id: 'noobai', label: 'NoobAI', parent: 'illustrious', modality: 'image', aliases: { civitaiBaseModel: ['NoobAI'] } },
  { id: 'pony', label: 'Pony', parent: 'sdxl', modality: 'image', aliases: { civitaiBaseModel: ['Pony'] } },
  { id: 'qwen-image', label: 'Qwen-Image', modality: 'image', aliases: {} },
  { id: 'qwen-image-2.1', label: 'Qwen-Image 2.1', parent: 'qwen-image', modality: 'image', aliases: { hfBaseModel: ['Qwen/Qwen-Image-2.1'] } },
  { id: 'qwen3', label: 'Qwen3', modality: 'text', aliases: {} },
  { id: 'qwen3.8-flash-next', label: 'Qwen3.8 Flash Next', parent: 'qwen3', modality: 'text', aliases: { ggufArchitecture: ['qwen3'] } },
]

export const targets: Target[] = [
  {
    id: 'comfyui/qwen-image-2.1',
    label: 'ComfyUI · Qwen-Image 2.1',
    view: 'comfyui',
    accepts: [
      { id: 'model', kind: 'diffusion-model', family: { is: 'qwen-image-2.1' }, formats: ['safetensors'], fit: 'native' },
      { id: 'lora', kind: 'lora', family: { within: 'qwen-image' }, fit: 'native' },
      { id: 'text-encoder', kind: 'text-encoder', family: { is: 'qwen-image-2.1' }, fit: 'native' },
      { id: 'vae', kind: 'vae', family: { is: 'qwen-image' }, fit: 'native' },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    id: 'comfyui/sdxl-illustrious',
    label: 'ComfyUI · SDXL Illustrious',
    view: 'comfyui',
    accepts: [
      { id: 'checkpoint-native', kind: 'checkpoint', family: { within: 'illustrious' }, fit: 'native' },
      { id: 'checkpoint-compat', kind: 'checkpoint', family: { within: 'sdxl' }, fit: 'compatible', note: 'SDXL base; Illustrious LoRAs and prompts may behave differently' },
      { id: 'lora-native', kind: 'lora', family: { within: 'illustrious' }, fit: 'native' },
      { id: 'lora-compat', kind: 'lora', family: { within: 'sdxl' }, fit: 'compatible', note: 'trained for base SDXL' },
      { id: 'vae', kind: 'vae', family: { within: 'sdxl' }, fit: 'native' },
    ],
    requires: [{ role: 'checkpoint', rule: 'checkpoint-native' }],
  },
  {
    id: 'strata/qwen3.8-flash-next',
    label: 'Strata · Qwen3.8 Flash Next',
    view: 'llm',
    accepts: [
      { id: 'model', kind: 'llm', family: { is: 'qwen3.8-flash-next' }, formats: ['gguf'], fit: 'native' },
      { id: 'projector', kind: 'llm-projector', family: { is: 'qwen3.8-flash-next' }, fit: 'native' },
    ],
    requires: [{ role: 'model', rule: 'model' }],
  },
]

export const taxonomy: Taxonomy = { kinds, families, targets }

export const searchHitsCivitai: CivitaiSearchHit[] = [
  {
    source: 'civitai', civitai: { type: 'LORA', baseModels: ['Illustrious'], version: 'v2', publishedAt: '2026-09-28T00:00:00Z' },
    id: '12345', name: 'Ink Wash Style', kind: 'lora', family: 'illustrious',
    baseModel: 'Illustrious', creator: { name: 'sumi-e', url: 'https://civitai.com/user/sumi-e' },
    tags: ['style', 'ink', 'monochrome'], stats: { downloads: 48213, likes: 3127, rating: 4.9, ratingCount: 210, at: '2026-09-28T00:00:00Z' },
    thumbnail: image('ink-wash', 1, 450, 600), nsfw: false, updatedAt: '2026-09-28T00:00:00Z', latest: '98765',
  },
  {
    source: 'civitai', civitai: { type: 'Checkpoint', baseModels: ['Illustrious'], version: 'v1.0' },
    id: '67890', name: 'Illustrious XL', kind: 'checkpoint', family: 'illustrious',
    baseModel: 'Illustrious', creator: { name: 'OnomaAIResearch' }, tags: ['anime', 'base model'],
    stats: { downloads: 912034, likes: 41022, rating: 4.8, ratingCount: 5109, at: '2026-09-20T00:00:00Z' },
    thumbnail: image('illustrious-xl', 1, 450, 600), nsfw: false, updatedAt: '2026-09-20T00:00:00Z', latest: '54321',
  },
  {
    source: 'civitai', civitai: { type: 'LoCon', baseModels: ['Illustrious', 'NoobAI'], version: 'v1', access: { kind: 'early', endsAt: '2026-10-14T00:00:00Z' } },
    id: '22446', name: 'Soft Cinematic LyCORIS', kind: 'lora', family: 'illustrious',
    baseModel: 'Illustrious', creator: { name: 'gradientgrove' }, tags: ['lighting', 'cinematic'],
    stats: { downloads: 6321, likes: 587, rating: 4.6, ratingCount: 44, at: '2026-08-14T00:00:00Z' },
    thumbnail: image('cinematic-lycoris', 2, 450, 600), nsfw: true, updatedAt: '2026-08-14T00:00:00Z', latest: '11223',
  },
]

export const searchHitsHf: HfSearchHit[] = [
  {
    source: 'hf',
    hf: {
      task: 'text-to-image', library: 'diffusers', parameters: 20_430_401_088, quantizations: [], dtypes: ['bf16'], trending: 420, gated: false,
      createdAt: '2026-08-01T00:00:00Z', license: 'apache-2.0', baseModels: [],
    },
    id: 'Qwen/Qwen-Image-2.1', name: 'Qwen-Image 2.1', kind: 'diffusion-model', family: 'qwen-image-2.1',
    baseModel: 'Qwen/Qwen-Image-2.1', creator: { name: 'Qwen', url: 'https://huggingface.co/Qwen' },
    tags: ['diffusers', 'text-to-image'], stats: { downloads: 203981, likes: 1842, at: '2026-09-01T00:00:00Z' },
    thumbnail: image('qwen-image', 1, 450, 450), nsfw: false, updatedAt: '2026-09-01T00:00:00Z', latest: 'a1b2c3d',
  },
  {
    source: 'hf',
    hf: {
      task: 'image-text-to-text', library: 'gguf', parameters: 176_943_899_520, quantizations: ['UD-IQ1_M', 'IQ3_XXS', 'Q4_K_M', 'Q8_0'], dtypes: [],
      trending: 236, gated: false, license: 'apache-2.0', baseModels: [{ repo: 'Qwen/Qwen3.8-Flash-Next', relation: 'quantized' }], architecture: 'qwen4exp',
    },
    id: 'Qwen/Qwen3.8-Flash-Next-GGUF', name: 'Qwen3.8 Flash Next (GGUF)', kind: 'llm', family: 'qwen3.8-flash-next',
    baseModel: 'Qwen/Qwen3.8-Flash-Next', creator: { name: 'Qwen' }, tags: ['gguf', 'text-generation'],
    stats: { downloads: 88123, likes: 904, at: '2026-09-15T00:00:00Z' },
    nsfw: false, updatedAt: '2026-09-15T00:00:00Z', latest: 'f9e8d7c',
  },
]

export function searchPage(hits: SearchHit[]): SearchPage {
  return { hits, next: null, total: hits.length }
}

const inkWashFileSha = fakeHash('ink-wash-v2.safetensors')

export const modelDetailCivitai: ModelDetail = {
  source: 'civitai', id: '12345', name: 'Ink Wash Style', kind: 'lora', family: 'illustrious',
  creator: { name: 'sumi-e', url: 'https://civitai.com/user/sumi-e' }, tags: ['style', 'ink', 'monochrome'],
  description: 'A LoRA trained on traditional ink wash (sumi-e) paintings; strongest between weight 0.6–0.9.',
  license: { name: 'Civitai Open RAIL-M', commercialUse: ['Image'], derivatives: true, credit: true },
  nsfw: false, stats: { downloads: 48213, likes: 3127, rating: 4.9, ratingCount: 210, at: '2026-09-28T00:00:00Z' },
  url: 'https://civitai.com/models/12345',
  versions: [
    {
      id: '98765', name: 'v2', baseModel: 'Illustrious', family: 'illustrious', kind: 'lora',
      publishedAt: '2026-09-28T00:00:00Z', triggerWords: ['ink wash', 'sumi-e'],
      files: [
        {
          path: 'ink-wash-v2.safetensors', name: 'ink-wash-v2.safetensors', size: 228_519_424,
          sha256: inkWashFileSha, format: 'safetensors', precisionHint: 'fp16', sizeTag: 'full', primary: true,
          pickleScan: 'Success', virusScan: 'Success', fileId: 1001,
          url: 'https://civitai.com/api/download/models/98765',
        },
      ],
      images: [image('ink-wash-1', 1), image('ink-wash-2', 1), image('ink-wash-3', 2)],
      description: 'Retrained on a larger set; less bleed at high weight.',
    },
    {
      id: '54433', name: 'v1', baseModel: 'Illustrious', family: 'illustrious', kind: 'lora',
      publishedAt: '2026-07-02T00:00:00Z', triggerWords: ['ink wash'],
      files: [
        {
          path: 'ink-wash-v1.safetensors', name: 'ink-wash-v1.safetensors', size: 215_040_000,
          sha256: fakeHash('ink-wash-v1.safetensors'), format: 'safetensors', precisionHint: 'fp16',
          sizeTag: 'full', primary: true, pickleScan: 'Success', virusScan: 'Success', fileId: 889,
          url: 'https://civitai.com/api/download/models/54433',
        },
      ],
      images: [image('ink-wash-v1', 1)],
    },
  ],
  card: '# Ink Wash Style\n\nA LoRA trained on traditional ink wash (sumi-e) paintings.\n\n## Usage\n\nUse the trigger words **ink wash** or **sumi-e**; best between weight 0.6 and 0.9.\n',
}

export const modelDetailHf: ModelDetail = {
  source: 'hf', id: 'Qwen/Qwen-Image-2.1', name: 'Qwen-Image 2.1', kind: 'diffusion-model', family: 'qwen-image-2.1',
  creator: { name: 'Qwen', url: 'https://huggingface.co/Qwen' }, tags: ['diffusers', 'text-to-image'],
  description: 'Qwen-Image 2.1 diffusion weights.', nsfw: false,
  stats: { downloads: 203981, likes: 1842, at: '2026-09-01T00:00:00Z' },
  url: 'https://huggingface.co/Qwen/Qwen-Image-2.1',
  versions: [
    {
      id: 'a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2', name: 'main', baseModel: 'Qwen/Qwen-Image-2.1',
      family: 'qwen-image-2.1', kind: 'diffusion-model', publishedAt: '2026-09-01T00:00:00Z', triggerWords: [],
      files: [
        {
          path: 'transformer/diffusion_pytorch_model.safetensors', name: 'diffusion_pytorch_model.safetensors',
          size: 12_884_901_888, sha256: fakeHash('qwen-image-2.1-transformer'), format: 'safetensors',
          precisionHint: 'bf16', url: 'https://huggingface.co/Qwen/Qwen-Image-2.1/resolve/main/transformer/diffusion_pytorch_model.safetensors',
        },
      ],
      variants: [{
        id: 'file:transformer/diffusion_pytorch_model.safetensors', label: 'diffusion_pytorch_model.safetensors', group: 'transformer',
        role: 'weights', layout: 'single', format: 'safetensors', quantization: 'bf16',
        files: ['transformer/diffusion_pytorch_model.safetensors'], size: 12_884_901_888, recommended: true,
      }],
      images: [image('qwen-image-sample-1', 1, 768, 512), image('qwen-image-sample-2', 1, 768, 512)],
    },
  ],
  hf: {
    task: 'text-to-image', library: 'diffusers', parameters: 20_430_401_088, quantizations: [], dtypes: ['bf16'], trending: 420, gated: false,
    createdAt: '2026-08-01T00:00:00Z', license: 'apache-2.0', baseModels: [],
  },
  card: '---\nbase_model: Qwen/Qwen-Image-2.1\nlibrary_name: diffusers\npipeline_tag: text-to-image\n---\n\n# Qwen-Image 2.1\n\nDiT text-to-image model.\n',
}

function summary(partial: Partial<ModelSummary> & Pick<ModelSummary, 'id' | 'name' | 'kind' | 'family' | 'format' | 'precision' | 'size' | 'source' | 'sourceRef'>): ModelSummary {
  return {
    tags: [], nsfw: false, triggerWords: [], links: [], createdAt: '2026-09-01T00:00:00Z', updatedAt: '2026-09-01T00:00:00Z',
    confidence: 0.93, ...partial,
  }
}

export const modelSummaries: ModelSummary[] = [
  summary({
    id: '01JAR1NKWASH00000000000001', name: 'Ink Wash Style', version: 'v2', kind: 'lora', variant: 'lora',
    family: 'illustrious', format: 'safetensors', precision: 'fp16', size: 228_519_424, source: 'civitai', sourceRef: 'civitai:12345@98765',
    preview: '01JAR1NKWASH00000000000001/preview.webp', tags: ['style', 'ink'], triggerWords: ['ink wash', 'sumi-e'],
    links: [{ view: 'comfyui', folder: 'loras/illustrious', name: 'ink-wash-v2.safetensors' }], confidence: 0.95,
  }),
  summary({
    id: '01JAR1CINE0000000000000002', name: 'Soft Cinematic LyCORIS', version: 'v1', kind: 'lora', variant: 'lokr',
    family: 'illustrious', format: 'safetensors', precision: 'fp16', size: 94_371_840, source: 'civitai', sourceRef: 'civitai:22446@44102',
    preview: '01JAR1CINE0000000000000002/preview.webp', tags: ['lighting', 'cinematic'], nsfw: true,
    links: [{ view: 'comfyui', folder: 'loras/illustrious', name: 'soft-cinematic-v1.safetensors' }], confidence: 0.88,
  }),
  summary({
    id: '01JAR1ILLU0000000000000003', name: 'Illustrious XL', version: 'v1.0', kind: 'checkpoint',
    family: 'illustrious', format: 'safetensors', precision: 'fp16', size: 6_938_040_320, source: 'civitai', sourceRef: 'civitai:67890@11223',
    preview: '01JAR1ILLU0000000000000003/preview.webp', tags: ['anime', 'base model'],
    links: [{ view: 'comfyui', folder: 'checkpoints/illustrious', name: 'illustrious-xl-v1.safetensors' }], confidence: 0.97,
  }),
  summary({
    id: '01JAR1QWEN0000000000000004', name: 'Qwen-Image 2.1', kind: 'diffusion-model',
    family: 'qwen-image-2.1', format: 'safetensors', precision: 'bf16', size: 12_884_901_888, source: 'hf',
    sourceRef: 'hf:Qwen/Qwen-Image-2.1@a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2',
    preview: '01JAR1QWEN0000000000000004/preview.webp', tags: ['diffusers', 'text-to-image'],
    links: [{ view: 'comfyui', folder: 'diffusion_models/qwen-image-2.1', name: 'qwen-image-2.1-bf16.safetensors' }],
    confidence: 0.99,
  }),
  summary({
    id: '01JAR1FLASH000000000000005', name: 'Qwen3.8 Flash Next', version: 'Q4_K_M', kind: 'llm',
    family: 'qwen3.8-flash-next', format: 'gguf', precision: 'gguf:Q4_K_M', size: 2_415_919_104, source: 'hf',
    sourceRef: 'hf:Qwen/Qwen3.8-Flash-Next-GGUF@f00dfeedf00dfeedf00dfeedf00dfeedf00dfeed',
    preview: '01JAR1FLASH000000000000005/preview.webp', tags: ['gguf', 'text-generation'],
    links: [{ view: 'llm', folder: 'qwen3.8-flash-next/Qwen3.8-Flash-Next-GGUF', name: 'qwen3.8-flash-next-q4_k_m.gguf' }],
    confidence: 0.91,
  }),
]

export function modelPage(items: ModelSummary[] = modelSummaries): ModelPage {
  const kindsFacet: Partial<Record<ModelSummary['kind'], number>> = {}
  const familiesFacet: Record<string, number> = {}
  const sourcesFacet: Record<string, number> = {}
  for (const item of items) {
    kindsFacet[item.kind] = (kindsFacet[item.kind] ?? 0) + 1
    if (item.family) familiesFacet[item.family] = (familiesFacet[item.family] ?? 0) + 1
    sourcesFacet[item.source] = (sourcesFacet[item.source] ?? 0) + 1
  }
  return { items, total: items.length, facets: { kinds: kindsFacet, families: familiesFacet, sources: sourcesFacet } }
}

export function recordFor(id: string): ModelRecord {
  const found = modelSummaries.find((item) => item.id === id) ?? modelSummaries[0]
  return {
    schema: 1, id: found.id, name: found.name, version: found.version,
    source: found.source === 'civitai'
      ? { type: 'civitai', modelId: 12345, versionId: 98765, fileIds: [1001] }
      : { type: 'hf', repo: 'Qwen/Qwen-Image-2.1', commit: 'a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2', paths: ['transformer/diffusion_pytorch_model.safetensors'] },
    files: [{ path: `store/${found.id}/${found.name.toLowerCase().replace(/\s+/g, '-')}.${found.format === 'gguf' ? 'gguf' : 'safetensors'}`, name: found.name, size: found.size, sha256: fakeHash(found.id), role: 'model', format: found.format }],
    classification: {
      kind: found.kind, variant: found.variant, family: found.family, format: found.format,
      precision: { dominant: found.precision, shares: found.precision ? { [found.precision]: 1 } : {}, mixed: false },
      confidence: found.confidence,
      claims: [
        { attr: 'kind', value: found.kind, from: found.source === 'civitai' ? 'civitai.type' : 'hf.pipeline_tag', weight: 0.9 },
        ...(found.family ? [{ attr: 'family' as const, value: found.family, from: found.source === 'civitai' ? 'civitai.baseModel' : 'hf.base_model', weight: 0.8 }] : []),
      ],
      conflicts: [],
    },
    overrides: {}, triggerWords: found.triggerWords, tags: found.tags,
    description: found.id === modelSummaries[0].id ? modelDetailCivitai.description : undefined,
    card: `cards/${found.id}.md`,
    media: found.preview ? [{ path: found.preview, role: 'preview', kind: 'image', width: 512, height: 768, nsfwLevel: found.nsfw ? 4 : 1 }] : [],
    license: found.source === 'civitai' ? modelDetailCivitai.license : undefined,
    creator: found.source === 'civitai' ? modelDetailCivitai.creator : modelDetailHf.creator,
    stats: { downloads: 1000, likes: 50, at: found.updatedAt },
    nsfw: found.nsfw, links: found.links, url: found.source === 'civitai' ? modelDetailCivitai.url : modelDetailHf.url,
    notes: '', origin: { via: 'download', at: found.createdAt },
    createdAt: found.createdAt, updatedAt: found.updatedAt, verifiedAt: found.updatedAt,
  }
}

export function modelViewFor(id: string): ModelView {
  const record = recordFor(id)
  return {
    record,
    fits: [
      record.classification.family === 'illustrious'
        ? { target: 'comfyui/sdxl-illustrious', level: 'native', rule: record.classification.kind === 'checkpoint' ? 'checkpoint-native' : 'lora-native', reason: 'Illustrious family match' }
        : record.classification.family === 'qwen-image-2.1'
        ? { target: 'comfyui/qwen-image-2.1', level: 'native', rule: 'model', reason: 'Qwen-Image 2.1 diffusion model' }
        : { target: 'strata/qwen3.8-flash-next', level: 'native', rule: 'model', reason: 'Qwen3.8 Flash Next GGUF' },
    ],
    paths: record.files.map((file) => `/libraries/comfyui/${file.path}`),
    media: record.media.map((item) => ({ url: picsum(item.path, item.width ?? 512, item.height ?? 768), role: item.role, kind: item.kind, width: item.width, height: item.height, nsfwLevel: item.nsfwLevel, meta: item.meta })),
    cardUrl: record.card ? `api/models/${id}/card` : undefined,
    // No stored page in this fixture data: resolves through the override, metadata or the family/base-model table only.
    sizes: sizesFor({
      override: record.overrides.sizes ?? null,
      stated: null,
      claims: record.classification.claims,
      baseModels: record.baseModel ? [record.baseModel] : [],
      family: record.overrides.family ?? record.classification.family,
    }),
    sampling: samplingFor({
      override: record.overrides.sampling ?? null,
      profile: record.profile ?? null,
      baseModels: record.baseModel ? [record.baseModel] : [],
      family: record.overrides.family ?? record.classification.family,
    }),
    profile: record.profile ?? null,
    learning: record.learning ?? { state: 'off', attempts: 0, at: record.updatedAt },
    nsfw: nsfwVerdict(record),
  }
}

function jobProgress(partial: Partial<Job['progress']>): Job['progress'] {
  return { stage: 'queued', bytesDone: 0, bytesTotal: null, filesDone: 0, filesTotal: null, speed: 0, eta: null, ...partial }
}

export const initialJobs: Job[] = [
  {
    id: '01JJOBDOWNLOADRUNNING00001', type: 'download', state: 'running', title: 'Ink Wash Style v2',
    params: { ref: 'civitai:12345@98765' },
    progress: jobProgress({ stage: 'downloading', bytesDone: 118_620_160, bytesTotal: 228_519_424, filesDone: 0, filesTotal: 1, speed: 9_460_000, eta: 12, current: 'ink-wash-v2.safetensors' }),
    modelIds: [], createdAt: '2026-10-05T17:58:00Z', startedAt: '2026-10-05T17:58:04Z',
  },
  {
    id: '01JJOBDOWNLOADDONE0000003', type: 'download', state: 'done', title: 'Illustrious XL v1.0',
    params: { ref: 'civitai:67890@54321' },
    progress: jobProgress({ stage: 'done', bytesDone: 6_938_040_320, bytesTotal: 6_938_040_320, filesDone: 1, filesTotal: 1, speed: 0, eta: 0 }),
    modelIds: ['01JAR1ILLU0000000000000003'], createdAt: '2026-10-05T15:40:00Z', startedAt: '2026-10-05T15:40:05Z', finishedAt: '2026-10-05T15:52:30Z',
  },
  {
    id: '01JJOBDOWNLOADFAIL00000004', type: 'download', state: 'failed', title: 'Soft Cinematic LyCORIS v1',
    params: { ref: 'civitai:22446@11223' },
    progress: jobProgress({ stage: 'downloading', bytesDone: 12_582_912, bytesTotal: 94_371_840, filesDone: 0, filesTotal: 1 }),
    error: 'Civitai returned 403 Early Access — this version requires purchase before download.',
    modelIds: [], createdAt: '2026-10-05T14:10:00Z', startedAt: '2026-10-05T14:10:05Z', finishedAt: '2026-10-05T14:10:40Z',
  },
]

export const viewStatuses: ViewStatus[] = [
  { view: 'comfyui', path: '/data/aimodels', mode: 'symlink', entries: 42, comfyExtraModelPaths: 'comfyui:\n  base_path: /data/aimodels\n  checkpoints: checkpoints\n  loras: loras\n  vae: vae\n  diffusion_models: diffusion_models\n' },
  { view: 'llm', path: '/data/strata/models', mode: 'hardlink', entries: 6 },
]

export const comfyEntries: Record<string, ComfyEntry[]> = {
  loras: [
    { name: 'illustrious/ink-wash-v2.safetensors', modelId: '01JAR1NKWASH00000000000001', kind: 'lora', family: 'illustrious', triggerWords: ['ink wash', 'sumi-e'], preview: picsum('ink-wash', 128, 128) },
    { name: 'illustrious/soft-cinematic-v1.safetensors', modelId: '01JAR1CINE0000000000000002', kind: 'lora', family: 'illustrious', triggerWords: [], preview: picsum('cinematic-lycoris', 128, 128) },
  ],
  checkpoints: [
    { name: 'illustrious/illustrious-xl-v1.safetensors', modelId: '01JAR1ILLU0000000000000003', kind: 'checkpoint', family: 'illustrious', triggerWords: [], preview: picsum('illustrious-xl', 128, 128) },
  ],
}

export const targetPlans: Record<string, TargetPlan> = {
  'comfyui/qwen-image-2.1': {
    target: 'comfyui/qwen-image-2.1',
    roles: [
      { role: 'model', rule: 'model', required: true, installed: [{ id: '01JAR1QWEN0000000000000004', name: 'Qwen-Image 2.1' }] },
      { role: 'text-encoder', rule: 'text-encoder', required: true, installed: [] },
      { role: 'vae', rule: 'vae', required: true, installed: [] },
    ],
    ready: false,
  },
  'comfyui/sdxl-illustrious': {
    target: 'comfyui/sdxl-illustrious',
    roles: [
      { role: 'checkpoint', rule: 'checkpoint-native', required: true, installed: [{ id: '01JAR1ILLU0000000000000003', name: 'Illustrious XL' }] },
    ],
    ready: true,
  },
  'strata/qwen3.8-flash-next': {
    target: 'strata/qwen3.8-flash-next',
    roles: [{ role: 'model', rule: 'model', required: true, installed: [{ id: '01JAR1FLASH000000000000005', name: 'Qwen3.8 Flash Next' }] }],
    ready: true,
  },
}

export const health: Health = {
  ok: true, version: '0.1.0-mock', api: 1, home: '/data/aimodels', keys: { hf: true, civitai: true }, assistant: false,
  models: modelSummaries.length, jobs: { running: 1, queued: 0 },
}

// --- Storage fixtures: the shapes the Storage view must handle ---------------------------------------

const GB = 1_000_000_000

/**
 * The records of the mock Storage report beside the ones made from `modelSummaries`: a diffusion model with three converted copies
 * (only one has uses), a merge (two parents in the library, one not), a forged LoRA, two duplicates, a LoRA of a family the host does
 * not want, records last asked for 5, 40 and 120 days ago, `other` records in ultralytics and sams, and one over 10 GB.
 */
export function storageFixtures(now = Date.now()): StorageRecord[] {
  const ago = (days: number) => new Date(now - days * 86_400_000).toISOString()
  const base = (id: string, name: string, bytes: number, patch: Partial<StorageRecord> = {}): StorageRecord => ({
    id: `01JMOCKSTORAGE${id.padStart(12, '0')}`, name, version: null, kind: 'lora', family: null, familyLabel: null, source: 'civitai', origin: 'download',
    sourceRef: null, createdAt: ago(200), lastAskedAt: null, bytes: Math.round(bytes), sharedBytes: 0, sharedWith: [], duplicateOf: [], extraBytes: 150_000, links: [], uses: [],
    copies: [], copyOf: null, variant: null, parents: [], children: [], hostWants: true, folder: null, missingFiles: 0, ...patch,
  })
  const link = (folder: string, name: string): ViewLink[] => [{ view: 'comfyui', folder, name }]
  const qwen = { kind: 'diffusion-model' as const, family: 'qwen-image-2.1', familyLabel: 'Qwen-Image 2.1' }

  const source = base('1', 'Qwen-Image 2.1', 40.9 * GB, {
    ...qwen, version: 'bf16', source: 'hf', sourceRef: 'hf:Qwen/Qwen-Image-2.1', lastAskedAt: ago(5), folder: 'diffusion_models',
    links: link('diffusion_models/qwen-image', 'qwen-image-2.1-bf16.safetensors'),
  })
  const copy = (n: string, recipe: string, label: string, bytes: number, name: string, patch: Partial<StorageRecord> = {}) =>
    base(n, `Qwen-Image 2.1 (${label})`, bytes, {
      ...qwen, version: 'bf16', source: 'local', origin: 'convert', copyOf: source.id, variant: { recipe, label }, createdAt: ago(60), folder: 'diffusion_models',
      links: link('diffusion_models/qwen-image', name), ...patch,
    })
  const int8 = copy('2', 'int8-convrot', 'INT8 ConvRot', 20.7 * GB, 'qwen-image-2.1-bf16.int8-convrot.safetensors', {
    lastAskedAt: ago(5), uses: [{ by: 'AIStudio · image stage', pinned: true }],
  })
  const fp8 = copy('3', 'fp8', 'FP8', 20.5 * GB, 'qwen-image-2.1-bf16.fp8.safetensors', { lastAskedAt: ago(120) })
  const gguf = copy('4', 'gguf-q8', 'GGUF Q8', 21.8 * GB, 'qwen-image-2.1-bf16.q8_0.gguf')
  source.copies = [int8.id, fp8.id, gguf.id]

  const photo = base('5', 'Qwen Photo Finetune', 12.3 * GB, { ...qwen, version: 'v3', lastAskedAt: ago(40), folder: 'diffusion_models', links: link('diffusion_models/qwen-image', 'qwen-photo-v3.safetensors') })
  const merge = base('6', 'Qwen Anime Blend', 20.5 * GB, {
    ...qwen, source: 'local', origin: 'merge', lastAskedAt: ago(5), folder: 'diffusion_models', links: link('diffusion_models/qwen-image', 'qwen-anime-blend.safetensors'),
    parents: [
      { id: source.id, name: source.name, role: 'base' },
      { id: photo.id, name: photo.name, role: 'model' },
      { id: null, name: 'Ink Wash (deleted)', role: 'lora' },
    ],
  })
  const forged = base('7', 'Soft Ink Forge', 380_000_000, {
    ...qwen, kind: 'lora', source: 'local', origin: 'forge', lastAskedAt: ago(40), folder: 'loras', links: link('loras/qwen', 'soft-ink-forge.safetensors'),
    parents: [{ id: source.id, name: source.name, role: 'lora' }],
  })
  source.children = [merge.id, forged.id]
  photo.children = [merge.id]

  const dupA = base('8', 'RealVis XL', 6.9 * GB, {
    kind: 'checkpoint', family: 'sdxl', familyLabel: 'SDXL', version: 'v5', folder: 'checkpoints', lastAskedAt: ago(40), links: link('checkpoints', 'realvisxl-v5.safetensors'),
  })
  const dupB = base('9', 'RealVis XL', 6.9 * GB, {
    kind: 'checkpoint', family: 'sdxl', familyLabel: 'SDXL', version: 'v5', source: 'hf', folder: 'checkpoints', links: link('checkpoints/old', 'realvisxl-v5-copy.safetensors'),
    duplicateOf: [dupA.id],
  })
  dupA.duplicateOf = [dupB.id]

  const unwanted = base('10', 'Flux Portrait Detail', 610_000_000, {
    family: 'flux1-dev', familyLabel: 'FLUX.1 [dev]', hostWants: false, lastAskedAt: ago(120), folder: 'loras', links: link('loras/flux', 'portrait-detail.safetensors'),
  })
  const other = (n: string, name: string, bytes: number, folder: string, file: string, patch: Partial<StorageRecord> = {}) =>
    base(n, name, bytes, { kind: 'other', source: 'hf', folder, links: link(folder, file), ...patch })

  return [
    source, int8, fp8, gguf, photo, merge, forged, dupA, dupB, unwanted,
    other('11', 'YOLOv8n Face', 6_200_000, 'ultralytics', 'bbox/face_yolov8n.pt', { lastAskedAt: ago(5) }),
    other('12', 'YOLOv8m Person', 52_000_000, 'ultralytics', 'segm/person_yolov8m-seg.pt'),
    other('13', 'SAM ViT-B', 375_000_000, 'sams', 'sam_vit_b_01ec64.pth', { lastAskedAt: ago(120) }),
    other('14', 'SAM ViT-H', 2.6 * GB, 'sams', 'sam_vit_h_4b8939.pth', { lastAskedAt: ago(40) }),
  ]
}

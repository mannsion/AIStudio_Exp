import { test } from 'bun:test'
import { loraStrengthFor } from '../src/sampling.ts'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { FAMILIES } from '../src/families.ts'
import { examplesRecipe, ownSamplingKeys, SAMPLING, samplingFor, samplingKeys } from '../src/sampling.ts'
import type { SamplingRecipe } from '../src/sampling.ts'
import type { ModelProfile } from '../src/profile.ts'
import { sizesFor } from '../src/sizes.ts'

const meta = (steps: number, cfgScale: number, sampler: string) => ({ steps, cfgScale, sampler })

test('examplesRecipe: normalized meta needs 2 carriers and 60% agreement per field; numbers without agreement take the median', () => {
  const found = examplesRecipe([
    { url: 'https://x/1', meta: meta(30, 5, 'Euler a') },
    { url: 'https://x/2', meta: meta(30, 7, 'Euler a') },
    { url: 'https://x/3', meta: meta(30, 6, 'Euler a') },
    { url: 'https://x/4' },
  ])
  assert(found)
  assertEquals(found.recipe.steps, 30)
  assertEquals(found.recipe.sampler, 'euler_ancestral')
  assertEquals(found.recipe.cfg, 6) // three different values: no agreement, so the median
  assertEquals(examplesRecipe([{ url: 'https://x/1', meta: meta(30, 5, 'Euler') }]), null) // one carrier is not enough
})

test('examplesRecipe: a sampler ComfyUI does not have says nothing; Forge display names map to ComfyUI\'s', () => {
  // Muse By Stable Yogi Krea2 V4.0's examples: Stable Yogi's Forge-only sampler and schedule, which ComfyUI would refuse
  const yogi = { steps: 12, cfgScale: 1, sampler: 'Stableyogi_krea2_normal', 'Schedule type': 'Stableyogi_krea2_normal' }
  const found = examplesRecipe([{ url: 'https://x/1', meta: yogi }, { url: 'https://x/2', meta: yogi }])
  assert(found)
  assertEquals(found.recipe.steps, 12)
  assertEquals(found.recipe.sampler, null)
  assertEquals(found.recipe.schedule, null)
  assertEquals(examplesRecipe([{ url: 'https://x/1', meta: meta(16, 2, 'ER SDE') }, { url: 'https://x/2', meta: meta(16, 2, 'ER SDE') }])?.recipe.sampler, 'er_sde')
  assertEquals(examplesRecipe([{ url: 'https://x/1', meta: meta(16, 2, 'res_multistep') }, { url: 'https://x/2', meta: meta(16, 2, 'res_multistep') }])?.recipe.sampler, 'res_multistep')
})

test('examplesRecipe and samplingFor: a glued ComfyUI name ("euler_simple") splits into sampler and scheduler, in examples and in the learned recipe', () => {
  // Radiance Chrome Voluptuous (Flux 3 Klein LoRA): Civitai's meta for its ComfyUI-made examples says sampler "euler_simple"
  const glued = { steps: 16, cfgScale: 1, sampler: 'euler_simple' }
  const found = examplesRecipe([{ url: 'https://x/1', meta: glued }, { url: 'https://x/2', meta: glued }])
  assert(found)
  assertEquals([found.recipe.sampler, found.recipe.schedule], ['euler', { kind: 'scheduler', scheduler: 'simple' }])
  assertEquals(examplesRecipe([{ url: 'https://x/1', meta: meta(20, 4, 'dpmpp_2m_sde_karras') }, { url: 'https://x/2', meta: meta(20, 4, 'dpmpp_2m_sde_karras') }])?.recipe.sampler, 'dpmpp_2m_sde')
  // the assistant copied the glued name into its recipe: served as ComfyUI's sampler, never as "euler_simple"
  const profile = { recipe: { value: { sampler: 'euler_simple', scheduler: 'simple', steps: 16, cfg: 1 }, evidence: [] } } as unknown as ModelProfile
  const learned = samplingFor({ profile, baseModels: [], family: null })
  assertEquals([learned?.sampler, learned?.steps, learned?.schedule], ['euler', 16, { kind: 'scheduler', scheduler: 'simple' }])
  const bogus = { recipe: { value: { sampler: 'Stableyogi_krea2_normal', scheduler: 'simple', steps: 12, cfg: 1 }, evidence: [] } } as unknown as ModelProfile
  assertEquals(samplingFor({ profile: bogus, baseModels: [], family: null })?.sampler, null)
  // MOSS-Image's learned recipe names the diffusers scheduler "flow_match": not ComfyUI's, so the recipe says nothing
  const moss = { recipe: { value: { sampler: 'euler', scheduler: 'flow_match', steps: 50, cfg: 3 }, evidence: [] } } as unknown as ModelProfile
  assertEquals(samplingFor({ profile: moss, baseModels: [], family: null }), null)
})

test('examplesRecipe: an embedded ComfyUI workflow is read', () => {
  const graph = {
    '1': { class_type: 'KSampler', inputs: { steps: 20, cfg: 4, sampler_name: 'dpmpp_2m', scheduler: 'karras', model: ['2', 0] } },
    '2': { class_type: 'CheckpointLoaderSimple', inputs: {} },
  }
  const found = examplesRecipe([{ url: 'https://x/1', meta: { comfy: graph } }, { url: 'https://x/2', meta: { comfy: graph } }])
  assert(found)
  assertEquals([found.recipe.steps, found.recipe.cfg, found.recipe.sampler], [20, 4, 'dpmpp_2m'])
  assertEquals(found.recipe.schedule, { kind: 'scheduler', scheduler: 'karras' })
})

const recipe = (steps: number): SamplingRecipe => ({ steps, cfg: 1, sampler: 'euler', schedule: null })
// a learned recipe counts only with a schedule (the card's scheduler name is one)
const profile = { schema: 1, model: 'stub', at: '2026-01-01T00:00:00Z', inputs: 'x', recipe: { value: { ...recipe(22), scheduler: 'simple' }, evidence: [] } } as unknown as ModelProfile

test('samplingFor: override, examples, assistant, base model, family, in that order', () => {
  const examples = { recipe: recipe(11), images: ['https://x/1'] }
  const baseModels = Object.keys(SAMPLING.baseModels)
  const family = Object.keys(SAMPLING.families)[0] ?? null
  const input = { override: recipe(1), examples, profile, baseModels, family }
  assertEquals(samplingFor(input)?.from, 'override')
  assertEquals(samplingFor({ ...input, override: null })?.from, 'examples')
  assertEquals(samplingFor({ ...input, override: null, examples: null })?.from, 'assistant')
  assertEquals(samplingFor({ ...input, override: null, examples: null, profile: null })?.from, baseModels.length > 0 ? 'base-model' : 'family')
  if (family) assertEquals(samplingFor({ baseModels: [], family })?.from, 'family')
  assertEquals(samplingFor({ baseModels: [], family: null }), null)
})

test('samplingFor: a table entry for this very model beats what its examples used', () => {
  // a file from Viggle's repository: the repo's entry (its turbo pattern) wins over a generic scheduler its examples might use
  const ownKeys = ownSamplingKeys({ type: 'hf', repo: 'Viggle/Qwen-Image-2.1-viggle-turbo', commit: 'c', paths: ['x.safetensors'] })
  const examples = { recipe: { steps: 5, cfg: 1, sampler: 'euler', schedule: { kind: 'scheduler' as const, scheduler: 'simple' } }, images: ['https://x/1'] }
  const sampling = samplingFor({ examples, baseModels: ownKeys, ownKeys, family: 'qwen-image-2.1' })
  assertEquals([sampling?.from, sampling?.basis, sampling?.steps, sampling?.schedule?.kind], ['base-model', 'Viggle/Qwen-Image-2.1-viggle-turbo', 6, 'flow'])
  // the user's own override still wins, and a model without its own entry keeps its examples (a Civitai merge sampled "simple")
  assertEquals(samplingFor({ override: recipe(9), examples, baseModels: ownKeys, ownKeys, family: null })?.from, 'override')
  const merge = ownSamplingKeys({ type: 'civitai', modelId: 2967502, versionId: 3393929 })
  const mergeSampling = samplingFor({ examples, baseModels: merge, ownKeys: merge, family: 'qwen-image-2.1' })
  assertEquals([mergeSampling?.from, mergeSampling?.schedule?.kind], ['examples', 'scheduler'])
})

test('samplingKeys: specific keys first, no duplicates', () => {
  const keys = samplingKeys({ source: { type: 'civitai', modelId: 7, versionId: 8 }, baseModel: 'Flux.1 D', pageBaseModels: ['Flux.1 D', 'Other'] })
  assertEquals(keys, ['civitai:7@8', 'civitai:7', 'Flux.1 D', 'Other'])
})

test('sampling.json: every family key is a real family', () => {
  const ids = new Set(FAMILIES.map((f) => f.id))
  for (const key of Object.keys(SAMPLING.families)) assert(ids.has(key), `unknown family "${key}"`)
})

test('sizesFor: the assistant outranks metadata but not the card', () => {
  const assistant = { native: [1024, 1024] as [number, number], sizes: [[1024, 1024]] as [number, number][], evidence: [{ url: 'https://x', quote: 'Trained at 1024x1024.' }] }
  const base = { override: null, stated: null, claims: [], baseModels: [], family: null, assistant }
  assertEquals(sizesFor(base)?.basis, 'Model assistant')
  assertEquals(sizesFor({ ...base, stated: { native: [832, 1216], sizes: [[832, 1216]] } as never })?.native, [832, 1216])
})

test('image engines of 2026-10: a Hub file key, a Civitai string or a family gives its recipe; checkpoints of one family differ by file', () => {
  const klein = 'black-forest-labs/flux-3-image-klein-comfy/diffusion_models/'
  const distilled = samplingFor({ baseModels: [], ownKeys: [`${klein}flux3-image-klein-int8-convrot.safetensors`], family: 'flux3-klein' })
  assertEquals([distilled?.steps, distilled?.cfg, distilled?.sampler, distilled?.negative], [16, 1, 'euler', false])
  assertEquals(distilled?.schedule, { kind: 'scheduler', scheduler: 'simple' })
  const base = samplingFor({ baseModels: ['Flux.3 Klein-base'], ownKeys: [], family: 'flux3-klein' })
  assertEquals([base?.steps, base?.cfg, base?.from], [50, 3.5, 'base-model'])
  // a Klein file with no key of its own has no recipe: the two checkpoints differ, so the family is not guessed
  assertEquals(samplingFor({ baseModels: [], ownKeys: [], family: 'flux3-klein' }), null)
  // Anima: the aesthetic file and the base take the family recipe, the turbo file its own
  const aesthetic = samplingFor({ baseModels: [], ownKeys: [], family: 'anima' })
  assertEquals([aesthetic?.steps, aesthetic?.cfg, aesthetic?.sampler, aesthetic?.from], [30, 4.5, 'er_sde', 'family'])
  const turbo = samplingFor({ baseModels: [], ownKeys: ['circlestone-labs/Anima/split_files/diffusion_models/anima-turbo-v1.1.safetensors'], family: 'anima' })
  assertEquals([turbo?.steps, turbo?.cfg, turbo?.sampler], [10, 1, 'euler'])
  // Z-Image: Turbo's family entry is the 8-step recipe; base's is the 40-step one
  const zTurbo = samplingFor({ baseModels: [], ownKeys: [], family: 'z-image-turbo' })
  assertEquals([zTurbo?.steps, zTurbo?.cfg, zTurbo?.sampler, zTurbo?.negative], [8, 1, 'res_multistep', false])
  const zBase = samplingFor({ baseModels: [], ownKeys: [], family: 'z-image-base' })
  assertEquals([zBase?.steps, zBase?.cfg, zBase?.from], [40, 4, 'family'])
  assertEquals(samplingFor({ baseModels: [], ownKeys: [], family: 'moss-image' })?.negative, true)
  assertEquals(samplingFor({ baseModels: [], ownKeys: [], family: 'chroma' })?.schedule, { kind: 'scheduler', scheduler: 'beta' })
  // Pony V7: no guidance is stated on its card, so the cfg is unset rather than guessed
  const pony = samplingFor({ baseModels: [], ownKeys: [], family: 'pony-v7' })
  assertEquals([pony?.steps, pony?.cfg], [30, null])
  // a repo key: NoobAI's v-pred Euler recipe (no scheduler is named by its card)
  const noob = samplingFor({ baseModels: [], ownKeys: ['Laxhar/noobai-XL-Vpred-1.0/NoobAI-XL-Vpred-v1.0.safetensors', 'Laxhar/noobai-XL-Vpred-1.0'], family: 'noobai' })
  assertEquals([noob?.steps, noob?.cfg, noob?.sampler, noob?.schedule], [30, 4.5, 'euler', null])
  // bigASP v2.5 by its Civitai model id; v2.0 (502468) has no recipe in the table
  const bigasp25 = samplingFor({ baseModels: ['Other'], ownKeys: ['civitai:1789765@2025412', 'civitai:1789765'], family: 'bigasp' })
  // a flow-matching SDXL: the constant shift (e^0 = 1) tells a host to sample it as a flow model (ModelSamplingSD3), Beta beside it
  assertEquals([bigasp25?.steps, bigasp25?.cfg, bigasp25?.sampler, bigasp25?.schedule], [40, 5, 'euler', { kind: 'flow', shift: { kind: 'constant', mu: 0 }, terminal: null }])
  assertEquals(samplingFor({ baseModels: ['SDXL 1.0'], ownKeys: ['civitai:502468@991916', 'civitai:502468'], family: 'bigasp' }), null)
  // the keys a Hub record is looked up by: one file first, then the repo
  assertEquals(
    ownSamplingKeys({ type: 'hf', repo: 'Laxhar/noobai-XL-Vpred-1.0', commit: 'c', paths: ['NoobAI-XL-Vpred-v1.0.safetensors'] }),
    ['Laxhar/noobai-XL-Vpred-1.0/NoobAI-XL-Vpred-v1.0.safetensors', 'Laxhar/noobai-XL-Vpred-1.0'],
  )
})

test('HiDream-O1 and Ideogram 4: a Comfy-Org file takes its own Dev or Full recipe, the family never guesses between them; Ideogram 4 takes its family recipe', () => {
  // Comfy-Org's repository holds both HiDream models and its page lists Full first, so the file's own key decides
  const pageBaseModels = ['HiDream-ai/HiDream-O1-Image', 'HiDream-ai/HiDream-O1-Image-Dev']
  const dev = samplingFor({ baseModels: pageBaseModels, ownKeys: ['Comfy-Org/HiDream-O1-Image/checkpoints/hidream_o1_image_dev_fp8_scaled.safetensors'], family: 'hidream-o1' })
  assertEquals([dev?.steps, dev?.cfg, dev?.sampler, dev?.negative, dev?.from], [28, 1, 'lcm', false, 'base-model'])
  // the Dev sigmas are the official predefined timesteps divided by 1000 (models/pipeline.py), at shift 1
  const officialDevTimesteps = [999, 987, 974, 960, 945, 929, 913, 895, 877, 857, 836, 814, 790, 764, 737, 707, 675, 640, 602, 560, 515, 464, 409, 347, 278, 199, 110, 8]
  assertEquals(dev?.schedule, { kind: 'flow', nodes: officialDevTimesteps.map((step) => step / 1000), shift: { kind: 'constant', mu: 0 } })
  const full = samplingFor({ baseModels: pageBaseModels, ownKeys: ['Comfy-Org/HiDream-O1-Image/checkpoints/hidream_o1_image_fp8_scaled.safetensors'], family: 'hidream-o1' })
  assertEquals([full?.steps, full?.cfg, full?.sampler, full?.negative], [50, 5, 'uni_pc_bh2', false])
  assertEquals(full?.schedule, { kind: 'flow', shift: { kind: 'constant', mu: Math.log(3) } })
  // HiDream-ai's own repositories: each one is its model; a HiDream file with no key of its own has no recipe
  assertEquals(samplingFor({ baseModels: ['HiDream-ai/HiDream-O1-Image-Dev'], ownKeys: [], family: 'hidream-o1' })?.steps, 28)
  assertEquals(samplingFor({ baseModels: ['HiDream-ai/HiDream-O1-Image'], ownKeys: [], family: 'hidream-o1' })?.steps, 50)
  assertEquals(samplingFor({ baseModels: [], ownKeys: [], family: 'hidream-o1' }), null)
  // Ideogram 4: one recipe for both DiTs, the Quality preset its docs name as the default; the node builds the sigmas, so no scheduler is named
  const ideogram = samplingFor({ baseModels: [], ownKeys: [], family: 'ideogram4' })
  assertEquals([ideogram?.steps, ideogram?.cfg, ideogram?.sampler, ideogram?.negative, ideogram?.schedule, ideogram?.from], [48, 7, 'euler', false, null, 'family'])
})

test('samplingFor: a learned recipe takes its schedule from the scheduler the card named, and without any schedule it is no recipe', () => {
  const family = Object.keys(SAMPLING.families)[0] ?? null
  const named = samplingFor({ profile, baseModels: [], family })
  assertEquals(named?.from, 'assistant')
  assertEquals(named?.schedule, { kind: 'scheduler', scheduler: 'simple' })
  const object = samplingFor({ profile: { ...profile, recipe: { value: { ...recipe(22), scheduler: { name: 'Beta' } }, evidence: [] } } as unknown as ModelProfile, baseModels: [], family })
  assertEquals(object?.schedule, { kind: 'scheduler', scheduler: 'beta' })
  const none = samplingFor({ profile: { ...profile, recipe: { value: recipe(22), evidence: [] } } as ModelProfile, baseModels: [], family })
  assertEquals(none?.from, family ? 'family' : undefined)
})

test('a LoRA strength from the examples needs two of them: one image\'s weight is no recommendation, two agree', () => {
  const image = (weight: number) => ({ url: 'x', width: 1, height: 1, nsfwLevel: 0, kind: 'image', meta: { resources: [{ name: 'MysticXXX-Moss-V1', weight }] } }) as unknown as Parameters<typeof loraStrengthFor>[0]['images'][number]
  const names = ['MysticXXX-Moss-V1.safetensors']
  if (loraStrengthFor({ profile: null, images: [image(0.2)], names }) !== null) throw new Error('one example decided a strength')
  const two = loraStrengthFor({ profile: null, images: [image(0.8), image(1)], names })
  if (!two || two.min !== 0.8 || two.max !== 1 || two.basis !== 'Its example images') throw new Error(JSON.stringify(two))
  const learned = loraStrengthFor({ profile: { loraStrength: { value: { recommended: 1, min: null, max: null } } } as unknown as Parameters<typeof loraStrengthFor>[0]['profile'], images: [image(0.2)], names })
  if (learned?.recommended !== 1 || learned.basis !== 'Model assistant') throw new Error(JSON.stringify(learned))
})

test('MiniMax H3 Image: 6 steps, guidance 1, euler/simple and no negative prompt, from its family', () => {
  const h3 = samplingFor({ baseModels: [], ownKeys: [], family: 'minimax-h3-image' })
  assertEquals([h3?.steps, h3?.cfg, h3?.sampler, h3?.schedule, h3?.negative, h3?.from], [6, 1, 'euler', { kind: 'scheduler', scheduler: 'simple' }, false, 'family'])
  assertEquals(samplingFor({ baseModels: [], ownKeys: [], family: 'minimax-h3' }), null)
})

test('Ideogram 4.6, Ming-Image 0.2, and SenseNova U1.6: family and turbo LoRA sampling recipes', () => {
  const id46 = samplingFor({ baseModels: [], ownKeys: [], family: 'ideogram4.6' })
  assertEquals([id46?.steps, id46?.cfg, id46?.sampler, id46?.negative], [12, 1, 'euler', false])
  const ming = samplingFor({ baseModels: [], ownKeys: [], family: 'ming-image-0.2' })
  assertEquals([ming?.steps, ming?.cfg, ming?.sampler, ming?.negative], [12, 1, 'euler', false])
  const sn = samplingFor({ baseModels: [], ownKeys: [], family: 'sensenova-u1.6' })
  assertEquals([sn?.steps, sn?.cfg, sn?.sampler, sn?.negative], [50, 4, 'euler', true])
  const snTurbo = samplingFor({ baseModels: [], ownKeys: ['Comfy-Org/SenseNova-U1/loras/sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors'], family: 'sensenova-u1.6' })
  assertEquals([snTurbo?.steps, snTurbo?.cfg, snTurbo?.leads], [8, 1, true])
})

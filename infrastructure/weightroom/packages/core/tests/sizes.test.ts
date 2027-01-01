import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { FAMILIES, familyFromCivitaiBaseModel } from '../src/families.ts'
import civitaiBaseModels from './fixtures/civitai-base-models.json' with { type: 'json' }
import { entrySizes, sizesFor, SIZES, statedSizes } from '../src/sizes.ts'
import type { SizeEntry, SizePair } from '../src/sizes.ts'

function areaOf([w, h]: readonly [number, number]): number {
  return w * h
}

test('every civitai base model resolves through baseModels, family lineage, or none', () => {
  for (const label of civitaiBaseModels.baseModels) {
    if (label in SIZES.baseModels || label in SIZES.none) continue
    const family = familyFromCivitaiBaseModel(label)
    const resolvesThroughFamily = family != null && [family, ...ancestorsOf(family)].some((id) => id in SIZES.families)
    assert(resolvesThroughFamily, `"${label}" resolves to no sizes entry, no family entry and is not in 'none'`)
  }
})

function ancestorsOf(familyId: string): string[] {
  const chain: string[] = []
  let current = FAMILIES.find((f) => f.id === familyId)
  while (current?.parent) {
    chain.push(current.parent)
    current = FAMILIES.find((f) => f.id === current!.parent)
  }
  return chain
}

test('every families key in sizes.json exists in FAMILIES', () => {
  const ids = new Set(FAMILIES.map((f) => f.id))
  for (const key of Object.keys(SIZES.families)) {
    assert(ids.has(key), `sizes.json families key "${key}" has no matching family`)
  }
})

function assertValidEntry(label: string, entry: SizeEntry) {
  const sizes = entrySizes(entry)
  assertEquals(sizes[0], entry.native, `${label}: native must be sizes[0]`)
  for (const [w, h] of sizes) {
    assert(w % 8 === 0 && h % 8 === 0, `${label}: ${w}x${h} not divisible by 8`)
    if (entry.multipleOf) {
      assert(w % entry.multipleOf === 0 && h % entry.multipleOf === 0, `${label}: ${w}x${h} not divisible by multipleOf ${entry.multipleOf}`)
    }
    if (entry.edge) {
      if (entry.edge.min != null) assert(w >= entry.edge.min && h >= entry.edge.min, `${label}: ${w}x${h} below edge.min ${entry.edge.min}`)
      if (entry.edge.max != null) assert(w <= entry.edge.max && h <= entry.edge.max, `${label}: ${w}x${h} above edge.max ${entry.edge.max}`)
    }
    if (entry.megapixels) {
      const mp = areaOf([w, h]) / (1024 * 1024)
      if (entry.megapixels.min != null) assert(mp >= entry.megapixels.min - 1e-6, `${label}: ${w}x${h} (${mp.toFixed(2)} MP) below megapixels.min ${entry.megapixels.min}`)
      if (entry.megapixels.max != null) assert(mp <= entry.megapixels.max + 1e-6, `${label}: ${w}x${h} (${mp.toFixed(2)} MP) above megapixels.max ${entry.megapixels.max}`)
    }
  }
  assert(entry.sources.length > 0, `${label}: needs at least one source`)
  assert(entry.sources.some((s) => s.url.startsWith('https://') && s.quote.trim().length > 0), `${label}: needs an https source with a non-empty quote`)
}

test('every families entry is internally consistent', () => {
  for (const [id, entry] of Object.entries(SIZES.families)) assertValidEntry(`families.${id}`, entry)
})

test('every baseModels entry is internally consistent', () => {
  for (const [label, entry] of Object.entries(SIZES.baseModels)) assertValidEntry(`baseModels.${label}`, entry)
})

test('statedSizes: both pairs from a qualifying line', () => {
  const found = statedSizes('Recommended resolution: 832x1216, 1024x1024')
  assertEquals(found?.sizes, [[832, 1216], [1024, 1024]])
})

test('statedSizes: square from "resolution of Npx"', () => {
  const found = statedSizes('resolution of 1024px is recommended')
  assertEquals(found?.sizes, [[1024, 1024]])
})

test('statedSizes: HTML tags and entities decoded', () => {
  const found = statedSizes('<p>Best sizes: 896&times;1152</p>')
  assertEquals(found?.sizes, [[896, 1152]])
})

test('statedSizes: a pair inside a URL/filename is not a size', () => {
  assertEquals(statedSizes('https://x/img-1024x1024.png'), null)
})

test('statedSizes: no keyword means no match even with a plausible pair', () => {
  assertEquals(statedSizes('trained for 1000x steps'), null)
})

test('sizesFor precedence: override beats card beats metadata beats base model beats family', () => {
  const withFamilyEntry = {
    claims: [{ attr: 'size' as const, value: '1536x1536', from: 'metadata:ss_resolution=(1536, 1536)', weight: 0.5 }],
    baseModels: [] as string[],
    family: 'illustrious',
  }

  const withOverride = sizesFor({ ...withFamilyEntry, override: { native: [2048, 2048] }, stated: { sizes: [[1234, 1234]], quote: 'q', label: 'l' } })
  assertEquals(withOverride?.from, 'override')
  assertEquals(withOverride?.native, [2048, 2048])
  // constraints still come from the base-model/family entry
  assertEquals(withOverride?.multipleOf, 64)

  const withCard = sizesFor({ ...withFamilyEntry, override: null, stated: { sizes: [[1234, 1234]], quote: 'q', label: 'l' } })
  assertEquals(withCard?.from, 'card')
  assertEquals(withCard?.native, [1234, 1234])

  const withMetadata = sizesFor({ ...withFamilyEntry, override: null, stated: null })
  assertEquals(withMetadata?.from, 'metadata')
  assertEquals(withMetadata?.native, [1536, 1536])

  // a real baseModels.json key ("SDXL Turbo"), no family so the base-model step is reachable
  const withBaseModel = sizesFor({ claims: [], baseModels: ['SDXL Turbo'], family: null, override: null, stated: null })
  assertEquals(withBaseModel?.from, 'base-model')
  assertEquals(withBaseModel?.native, [512, 512])

  const withFamily = sizesFor({ claims: [], baseModels: [], family: 'illustrious', override: null, stated: null })
  assertEquals(withFamily?.from, 'family')

  assertEquals(sizesFor({ claims: [], baseModels: [], family: null, override: null, stated: null }), null)
})

test("sizesFor: a profile size grounded in an example image's dimensions is ignored for the family's", () => {
  // the stored profile of "Aisha NSFW [Qwen 2.1 Turbo]": one example picture's pixel size, not a statement about the model
  const imageDims = { native: [864, 1536] as SizePair, sizes: [[864, 1536]] as SizePair[], evidence: [{ url: 'https://civitai.com/api/v1/model-versions/3446964', quote: '"width":864,"height":1536' }] }
  const aisha = sizesFor({ claims: [], baseModels: [], family: 'qwen-image-2.1', override: null, stated: null, assistant: imageDims })
  assertEquals([aisha?.from, aisha?.native], ['family', SIZES.families['qwen-image-2.1'].native])
  const paramsLine = { ...imageDims, evidence: [{ url: 'https://civitai.com/images/1', quote: 'Steps: 8, Sampler: euler, Seed: 7, Size: 864x1536' }] }
  assertEquals(sizesFor({ claims: [], baseModels: [], family: 'qwen-image-2.1', override: null, stated: null, assistant: paramsLine })?.from, 'family')

  // the author's own words still win, even smaller than the family's native size
  const author = { ...imageDims, evidence: [{ url: 'https://civitai.com/models/1', quote: 'Trained at 864x1536, use that size.' }] }
  const stated = sizesFor({ claims: [], baseModels: [], family: 'qwen-image-2.1', override: null, stated: null, assistant: author })
  assertEquals([stated?.from, stated?.native, stated?.sources.map((s) => s.quote)], ['assistant', [864, 1536], ['Trained at 864x1536, use that size.']])

  // and an override beats everything
  const set = sizesFor({ claims: [], baseModels: [], family: 'qwen-image-2.1', override: { native: [1024, 1024] }, stated: null, assistant: author })
  assertEquals([set?.from, set?.native], ['override', [1024, 1024]])
})

test("sizesFor: a header size smaller than the family's native size does not replace it", () => {
  const claims = [{ attr: 'size' as const, value: '1024x1024', from: 'metadata:ss_resolution=(1024, 1024)', weight: 0.5 }]
  const qwen = sizesFor({ claims, baseModels: [], family: 'qwen-image-2.1', override: null, stated: null })
  assertEquals([qwen?.from, qwen?.native], ['family', SIZES.families['qwen-image-2.1'].native])
  // with no table entry the header is still the best there is
  assertEquals(sizesFor({ claims, baseModels: [], family: null, override: null, stated: null })?.from, 'metadata')
})

test('sizesFor: family lineage names the ancestor in the basis', () => {
  // FLUX.1 Krea has no entry of its own, so its FLUX.1 parent's applies (Chroma has its own entry since 2026-10-19)
  const found = sizesFor({ claims: [], baseModels: [], family: 'flux1-krea', override: null, stated: null })
  assertEquals(found?.from, 'family')
  assert(found!.basis.includes('Flux.1') && found!.basis.includes("Flux.1 Krea's parent"), found!.basis)
})

test('image engines of 2026-10: sizes resolve through their families with the constraints each card or code states', () => {
  const klein = sizesFor({ claims: [], baseModels: ['Flux.3 Klein'], family: 'flux3-klein', override: null, stated: null })
  assertEquals([klein?.from, klein?.native, klein?.multipleOf, klein?.megapixels], ['family', [2048, 2048], 16, { max: 4 }])
  const moss = sizesFor({ claims: [], baseModels: ['MOSS Image'], family: 'moss-image', override: null, stated: null })
  assertEquals([moss?.native, moss?.multipleOf, moss?.megapixels], [[1024, 1024], 16, { max: 2 }])
  const anima = sizesFor({ claims: [], baseModels: ['Anima'], family: 'anima', override: null, stated: null })
  assertEquals([anima?.native, anima?.edge], [[1024, 1024], { min: 512, max: 1536 }])
  const chroma = sizesFor({ claims: [], baseModels: ['Chroma'], family: 'chroma', override: null, stated: null })
  assertEquals([chroma?.native, chroma?.multipleOf], [[1152, 1152], 16])
  // the Civitai base model's own entry carries the AuraFlow constraint for Pony V7 and AuraFlow alike
  const pony = sizesFor({ claims: [], baseModels: ['Pony V7'], family: 'pony-v7', override: null, stated: null })
  assertEquals([pony?.from, pony?.multipleOf, pony?.edge], ['base-model', 16, { min: 768, max: 1536 }])
  const aura = sizesFor({ claims: [], baseModels: ['AuraFlow'], family: 'auraflow', override: null, stated: null })
  assertEquals([aura?.from, aura?.multipleOf], ['base-model', 16])
  // an HF record of a Z-Image child has no entry of its own: the parent's size applies and says so
  const turbo = sizesFor({ claims: [], baseModels: ['Tongyi-MAI/Z-Image-Turbo'], family: 'z-image-turbo', override: null, stated: null })
  assertEquals(turbo?.from, 'family')
  assert(turbo!.basis.includes('Z-Image family'), turbo!.basis)
  assertEquals(turbo?.megapixels, { min: 0.25, max: 4 })
  // HiDream-O1's Civitai string keeps its own entry (the card's 2,048 square), and its patch size of 32 snaps the sizes
  const hidream = sizesFor({ claims: [], baseModels: ['HiDream-O1'], family: 'hidream-o1', override: null, stated: null })
  assertEquals([hidream?.from, hidream?.native, hidream?.multipleOf], ['base-model', [2048, 2048], 32])
  // a Hub repo of HiDream-O1 has no entry of its own: the family's size and its multiple of 32 apply
  const hidreamRepo = sizesFor({ claims: [], baseModels: ['HiDream-ai/HiDream-O1-Image'], family: 'hidream-o1', override: null, stated: null })
  assertEquals([hidreamRepo?.from, hidreamRepo?.multipleOf], ['family', 32])
  // Ideogram 4 has no Civitai string: its family's size applies, with the card's multiples of 16 from 256 to 2,048
  const ideogram = sizesFor({ claims: [], baseModels: ['ideogram-ai/ideogram-4-fp8'], family: 'ideogram4', override: null, stated: null })
  assertEquals([ideogram?.from, ideogram?.native, ideogram?.multipleOf, ideogram?.edge], ['family', [1024, 1024], 16, { min: 256, max: 2048 }])
  // the coverage moves: Flux.3 and Anima now resolve through their families, and Krea 3 is the one new value left unmapped
  assert(!('Flux.3' in SIZES.none) && !('Anima' in SIZES.none))
  assert('Krea 3' in SIZES.none)
})

test('MiniMax H3 Image: 4096x4096 (16.8 MP) by default, multiples of 32, at most 20 MP, with the 4 MP sizes still offered', () => {
  const h3 = sizesFor({ claims: [], baseModels: [], family: 'minimax-h3-image', override: null, stated: null })
  assertEquals([h3?.from, h3?.native, h3?.multipleOf, h3?.megapixels], ['family', [4096, 4096], 32, { max: 20 }])
  for (const size of [[2048, 2048], [4736, 3552], [5024, 3360], [5472, 3072], [6272, 2688]]) {
    assert(h3!.sizes.some(([w, h]) => w === size[0] && h === size[1]), `${size} offered`)
  }
  // not inherited from, nor given to, the H3 video family (which has no sizes)
  assertEquals(sizesFor({ claims: [], baseModels: [], family: 'minimax-h3', override: null, stated: null }), null)
})

test('Ideogram 4.6, Ming-Image 0.2, and SenseNova U1.6: family sizes resolve cleanly', () => {
  const id46 = sizesFor({ claims: [], baseModels: ['Ideogram 4.6'], family: 'ideogram4.6', override: null, stated: null })
  assertEquals([id46?.native, id46?.multipleOf], [[1024, 1024], 32])
  const ming = sizesFor({ claims: [], baseModels: [], family: 'ming-image-0.2', override: null, stated: null })
  assertEquals([ming?.native, ming?.multipleOf], [[2048, 2048], 8])
  const mingLayer = sizesFor({ claims: [], baseModels: [], family: 'ming-image-0.2-layer', override: null, stated: null })
  assertEquals([mingLayer?.native, mingLayer?.multipleOf], [[1024, 1024], 8])
  const sn = sizesFor({ claims: [], baseModels: [], family: 'sensenova-u1.6', override: null, stated: null })
  assertEquals([sn?.native, sn?.multipleOf], [[1024, 1024], 32])
})

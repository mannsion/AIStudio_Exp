import { test } from 'bun:test'
import type { ForgeDraft, RackLora, Signature } from '../../src/plugins/model-studio/contracts/types.ts'
import { composeSpec, draftComponents, estimateRank, runtimeSpecFor } from '../../src/plugins/model-studio/domain/forge.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const ev = { inside: 1, outside: 0, specificity: 1, score: 1 }
const ref = (k: number, sha256 = 'aa', module = 'attn.to_q', block: number | 'global' = 2) => ({ sha256, block, module, k })
const sig = (id: string, components: Signature['components']): Signature => ({ id, name: id, feature: 'f', components, source: { render: 'r' }, causal: null, createdAt: 0 })
const draft = (parts: ForgeDraft['parts'], extra: ForgeDraft['extra'] = [], rank: number | null = null): ForgeDraft => ({
  id: 'd', parts, extra, rank, previews: [], saved: null, createdAt: 0, updatedAt: 0,
  form: { name: 'My Hat!', description: 'd', triggers: ['hat'], tags: ['x'], strength: 0.9, examples: [] },
})
const rack = (lora: string, sha256: string, extra: Partial<RackLora> = {}): RackLora => ({ lora, sha256, name: lora, strength: 1, muted: false, blocks: null, components: null, ...extra })

test('compose dedupes, sums and keeps negatives', () => {
  const signatures = [sig('s1', [{ ref: ref(0), scale: 1, evidence: ev }, { ref: ref(1), scale: -0.5, evidence: ev }]), sig('s2', [{ ref: ref(0), scale: 1, evidence: ev }, { ref: ref(3, 'bb'), scale: 1, evidence: ev }])]
  const spec = composeSpec(draft([{ signature: 's1', scale: 1 }, { signature: 's2', scale: 0.5 }], [{ ref: ref(3, 'bb'), scale: -0.5 }]), signatures, [{ name: 'A', sha256: 'aa' }])
  assert(spec.sources.length === 1 && spec.sources[0].name === 'A')
  const byK = (source: number, k: number) => spec.components.find((item) => item.source === source && item.k === k)
  assert(byK(0, 0)!.scale === 1.5 && byK(0, 1)!.scale === -0.5)
  assert(!byK(1, 3), 'a net zero is dropped')
  assert(spec.components[0].module === '2.attn.to_q' && spec.filename === 'my-hat')
  assert(draftComponents(draft([]), []).length === 0)
})

test('estimateRank counts the busiest module', () => {
  const spec = { rank: 2, components: [0, 1, 2].map((k) => ({ source: 0, module: '1.attn.to_q', k, scale: 1 })).concat([{ source: 0, module: '1.attn.to_k', k: 0, scale: 1 }]) }
  const result = estimateRank(spec)
  assert(result.exact === 3 && result.rank === 2 && result.modules === 2)
  assert(estimateRank({ ...spec, rank: null }).rank === 3)
})

test('runtime spec of a rack skips muted loras and keeps masks', () => {
  const spec = runtimeSpecFor([rack('a.safetensors', 'aa', { components: { '1.attn.to_q': [0, 2] }, blocks: [1] }), rack('b.safetensors', 'bb', { muted: true })])
  assert(spec.loras.length === 1 && spec.loras[0].components!['1.attn.to_q'].length === 2 && spec.loras[0].blocks![0] === 1)
})

test('a virtual draft previews as on-lists and scales over its sources', () => {
  const signatures = [sig('s1', [{ ref: ref(0), scale: 1, evidence: ev }, { ref: ref(4), scale: -1, evidence: ev }])]
  const spec = composeSpec(draft([{ signature: 's1', scale: 1 }]), signatures, [{ name: 'A', sha256: 'aa' }])
  const runtime = runtimeSpecFor([], { spec, sources: [rack('a.safetensors', 'aa')], strength: 0.9 })
  const [lora] = runtime.loras
  assert(lora.name === 'a.safetensors' && lora.strength === 0.9)
  assert(lora.components!['2.attn.to_q'].join() === '0,4' && lora.scales!['2.attn.to_q']['4'] === -1)
  // only the modules the draft takes take part: an untaken one, in a block or a global layer, stays off
  assert(lora.only === true && lora.components!['3.attn.to_q'] === undefined && Object.keys(lora.components!).length === 1)
})

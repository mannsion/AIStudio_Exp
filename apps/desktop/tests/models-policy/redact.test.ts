import { test } from 'bun:test'
import { createRedactor, HIDDEN_MODEL_TEXT } from '../../src/server/models-policy/redact.ts'
import { sourceNsfw } from '../../src/lib/models-policy/policy.ts'
import { modelDocs } from '../../src/server/image-inference/model-docs.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('a hidden model is never named: its loader name, file name and stem, in text and in tool results', () => {
  const redact = createRedactor(['sdxl/spicy-merge-v3.safetensors', 'loras/x.safetensors'])
  const said = redact.text('Using sdxl/spicy-merge-v3.safetensors (spicy-merge-v3.safetensors), a.k.a. spicy-merge-v3, with loras/x.safetensors.')
  assert(!said.includes('spicy') && !said.includes('loras/x') && said.split(HIDDEN_MODEL_TEXT).length === 5, said)
  assert(redact.text('the word x alone and spicy-merge-v30') === 'the word x alone and spicy-merge-v30', 'a short stem or a longer word is left alone')
  const output = redact.value({ in_use: { model: 'sdxl/spicy-merge-v3.safetensors', loras: ['loras/x.safetensors'] }, steps: 30, ok: true })
  assert(JSON.stringify(output) === JSON.stringify({ in_use: { model: HIDDEN_MODEL_TEXT, loras: [HIDDEN_MODEL_TEXT] }, steps: 30, ok: true }), JSON.stringify(output))
  const nothing = createRedactor([])
  assert(nothing.text('sdxl/spicy-merge-v3.safetensors') === 'sdxl/spicy-merge-v3.safetensors', 'nothing hidden: nothing changes')
})

test('a model known only from its source is NSFW by its flag or by an explicit term, as Weightroom judges installed ones', () => {
  assert(sourceNsfw({ nsfw: true, name: 'Landscapes' }))
  assert(!sourceNsfw({ nsfw: false, name: 'Landscapes', tags: ['nature'] }))
  assert(sourceNsfw({ nsfw: false, name: 'Some LoRA', tags: ['nsfw'] }), 'a source that marks an explicit LoRA safe is overruled by its tags')
})

test('a workspace that hides NSFW reads only the PG and PG-13 examples of a model page', () => {
  const image = (nsfwLevel: number, prompt: string) => ({ url: prompt, role: 'gallery' as const, kind: 'image' as const, nsfwLevel, meta: { prompt: `${prompt} <lora:${prompt}-lora:0.5>` } })
  const view = { record: { name: 'M', triggerWords: [], tags: [], media: [], overrides: {}, classification: {}, description: '' }, media: [image(1, 'calm'), image(2, 'mild'), image(8, 'explicit'), image(0, 'unrated')] }
  const all = modelDocs(view as never, null)
  const safe = modelDocs(view as never, null, null, new Map(), { sfw: true })
  assert(all.examples.length === 4 && all.loras.some((lora) => lora.name === 'explicit-lora'))
  assert(safe.examples.map((example) => example.prompt.split(' ')[0]).join() === 'calm,mild,unrated' && !safe.loras.some((lora) => lora.name === 'explicit-lora'), JSON.stringify(safe.examples))
})

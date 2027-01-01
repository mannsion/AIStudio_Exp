import { test } from 'bun:test'
import { MAX_REPORTED_NAMES, modelFilesOf } from '../../src/lib/engines/model-files.ts'
import { reportModelUse } from '../../src/server/weightroom/usage.ts'

function same(actual: unknown, expected: unknown, message = 'Values differ') {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(`${message}: ${JSON.stringify(actual)} !== ${JSON.stringify(expected)}`)
}

test('modelFilesOf collects the model file names a graph loads, nested lists included, once each', () => {
  const graph = {
    '1': { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: 'illustrious/foo.safetensors' } },
    '2': { class_type: 'LoraLoader', inputs: { lora_name: 'loras/x.safetensors', strength_model: 0.8, model: ['1', 0] } },
    '3': { class_type: 'LoraLoader', inputs: { lora_name: 'loras/x.safetensors' } },
    '4': { class_type: 'UnetLoaderGGUF', inputs: { unet_name: 'Q4/flux.GGUF' } },
    '5': { class_type: 'Multi', inputs: { loras: [{ name: 'a/b.pt', weight: 1 }, { name: 'c.sft' }], other: { deep: ['d.onnx', 'e.pth', 'f.bin', 'g.ckpt'] } } },
    '6': { class_type: 'CLIPTextEncode', inputs: { text: 'a photo of foo.safetensors in a field', seed: 4, image: { __upload: 'image' } } },
    '7': { class_type: 'LoadImage', inputs: { image: 'photo.png', other: 'model.safetensors.txt' } },
  }
  same(modelFilesOf(graph), ['Q4/flux.GGUF', 'a/b.pt', 'c.sft', 'd.onnx', 'e.pth', 'f.bin', 'g.ckpt', 'illustrious/foo.safetensors', 'loras/x.safetensors'])
  same(modelFilesOf(null), [])
  same(modelFilesOf({ a: 'x'.repeat(300) + '.safetensors' }), [], 'a name over 300 characters is left out')
  same(modelFilesOf(Object.fromEntries(Array.from({ length: 250 }, (_, index) => [`n${index}`, `m${index}.safetensors`]))).length, MAX_REPORTED_NAMES)
})

test('reportModelUse sends the names without waiting, says nothing for a graph with no model, and a refusal never throws (logged once a minute)', async () => {
  const sent: string[][] = []
  reportModelUse({ a: { inputs: { m: 'm.safetensors' } } }, { reportUsage: (names) => { sent.push(names); return Promise.resolve({ matched: 1 }) } })
  reportModelUse({ a: { inputs: { text: 'hello' } } }, { reportUsage: () => { throw new Error('must not be called') } })
  await Promise.resolve()
  same(sent, [['m.safetensors']])

  const warnings: unknown[][] = []
  const warn = console.warn
  console.warn = (...args: unknown[]) => { warnings.push(args) }
  try {
    const refuse = { reportUsage: () => Promise.reject(new Error('Weightroom refused.')) }
    let clock = Math.max(10_000_000, Date.now() + 120_000)
    reportModelUse({ m: 'a.safetensors' }, refuse, () => clock)
    reportModelUse({ m: 'a.safetensors' }, refuse, () => clock + 1000)
    await new Promise((resolve) => setTimeout(resolve, 10))
    same(warnings.length, 1, 'one warning for two refusals')
    clock += 61_000
    reportModelUse({ m: 'a.safetensors' }, refuse, () => clock)
    await new Promise((resolve) => setTimeout(resolve, 10))
    same(warnings.length, 2, 'a minute later it is logged again')
  } finally {
    console.warn = warn
  }
})

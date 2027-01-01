import { test } from 'bun:test'
import { assert, assertEquals, assertThrows } from '@weightroom/core/test-assert'
import { airFor, civitaiPageUrl, formatReference, parseReference, ReferenceParseError } from '../src/references.ts'
import type { Reference } from '../src/types.ts'

test('parseReference: civitai short forms', () => {
  assertEquals(parseReference('civitai:1234'), { source: 'civitai', modelId: 1234 })
  assertEquals(parseReference('civitai:1234@5678'), { source: 'civitai', modelId: 1234, versionId: 5678 })
})

test('parseReference: civitai URLs', () => {
  assertEquals(
    parseReference('https://civitai.com/models/257749'),
    { source: 'civitai', modelId: 257749 },
  )
  assertEquals(
    parseReference('https://civitai.com/models/257749/pony-diffusion-v6-xl'),
    { source: 'civitai', modelId: 257749 },
  )
  assertEquals(
    parseReference('https://civitai.com/models/257749?modelVersionId=290640'),
    { source: 'civitai', modelId: 257749, versionId: 290640 },
  )
  assertEquals(
    parseReference('https://civitai.com/model-versions/290640'),
    { source: 'civitai', versionId: 290640 },
  )
  assertEquals(
    parseReference('https://civitai.com/api/download/models/290640'),
    { source: 'civitai', versionId: 290640 },
  )
  // alternate domain
  assertEquals(
    parseReference('https://civitai.red/models/257749'),
    { source: 'civitai', modelId: 257749 },
  )
})

test('parseReference: AIR', () => {
  assertEquals(
    parseReference('urn:air:sdxl:lora:civitai:123@456'),
    { source: 'civitai', modelId: 123, versionId: 456 },
  )
})

test('parseReference: bare sha256 → civitai-hash', () => {
  const hash = 'a'.repeat(64)
  assertEquals(parseReference(hash), { source: 'civitai-hash', sha256: hash })
  assertEquals(parseReference(hash.toUpperCase()), { source: 'civitai-hash', sha256: hash })
})

test('parseReference: hf short form', () => {
  assertEquals(parseReference('hf:Qwen/Qwen-Image'), { source: 'hf', repo: 'Qwen/Qwen-Image' })
  assertEquals(
    parseReference('hf:Qwen/Qwen-Image@abc123'),
    { source: 'hf', repo: 'Qwen/Qwen-Image', revision: 'abc123' },
  )
  assertEquals(
    parseReference('hf:Qwen/Qwen-Image@abc123:unet/model.safetensors'),
    { source: 'hf', repo: 'Qwen/Qwen-Image', revision: 'abc123', path: 'unet/model.safetensors' },
  )
})

test('parseReference: hf URLs', () => {
  assertEquals(
    parseReference('https://huggingface.co/black-forest-labs/FLUX.1-dev'),
    { source: 'hf', repo: 'black-forest-labs/FLUX.1-dev' },
  )
  assertEquals(
    parseReference('https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/main'),
    { source: 'hf', repo: 'black-forest-labs/FLUX.1-dev', revision: 'main' },
  )
  assertEquals(
    parseReference('https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/flux1-dev.safetensors'),
    { source: 'hf', repo: 'black-forest-labs/FLUX.1-dev', revision: 'main', path: 'flux1-dev.safetensors' },
  )
  assertEquals(
    parseReference('https://huggingface.co/Qwen/Qwen-Image/resolve/main/transformer/diffusion_pytorch_model.safetensors'),
    {
      source: 'hf',
      repo: 'Qwen/Qwen-Image',
      revision: 'main',
      path: 'transformer/diffusion_pytorch_model.safetensors',
    },
  )
})

test('parseReference: plain org/repo → hf', () => {
  assertEquals(parseReference('Qwen/Qwen-Image'), { source: 'hf', repo: 'Qwen/Qwen-Image' })
})

test('parseReference: other http(s) URL → url', () => {
  assertEquals(
    parseReference('https://example.com/models/foo.safetensors'),
    { source: 'url', url: 'https://example.com/models/foo.safetensors' },
  )
})

test('parseReference: garbage throws ReferenceParseError', () => {
  for (const bad of ['', '   ', 'not a reference', 'civitai:', 'hf:', '::::']) {
    assertThrows(() => parseReference(bad), ReferenceParseError)
  }
})

test('formatReference round-trips every accepted form', () => {
  const cases: Reference[] = [
    { source: 'civitai', modelId: 1234 },
    { source: 'civitai', modelId: 1234, versionId: 5678 },
    { source: 'civitai-hash', sha256: 'b'.repeat(64) },
    { source: 'hf', repo: 'Qwen/Qwen-Image' },
    { source: 'hf', repo: 'Qwen/Qwen-Image', revision: 'abc123' },
    { source: 'hf', repo: 'Qwen/Qwen-Image', revision: 'abc123', path: 'unet/model.safetensors' },
    { source: 'url', url: 'https://example.com/x.safetensors' },
  ]
  for (const ref of cases) {
    const printed = formatReference(ref)
    assertEquals(parseReference(printed), ref, `round trip for ${JSON.stringify(ref)} via ${printed}`)
  }
})

test('formatReference: version-only civitai prints a URL (no short form exists)', () => {
  const printed = formatReference({ source: 'civitai', versionId: 999 })
  assertEquals(printed, 'https://civitai.com/model-versions/999')
  assertEquals(parseReference(printed), { source: 'civitai', versionId: 999 })
})

test('airFor builds a well-formed AIR string', () => {
  const air = airFor('lora', 'illustrious', 123, 456)
  assert(air.startsWith('urn:air:'))
  assertEquals(air, 'urn:air:sdxl:lora:civitai:123@456')
  assertEquals(airFor('checkpoint', 'flux1-dev', 1, 2), 'urn:air:flux1:model:civitai:1@2')
  assertEquals(airFor('other', null, 1, 2), 'urn:air:unknown:other:civitai:1@2')
})

test('civitai front ends: either domain parses, page links go to the one that shows the content', () => {
  assertEquals(parseReference('https://civitai.red/models/1811313?modelVersionId=3082662'), { source: 'civitai', modelId: 1811313, versionId: 3082662 })
  assertEquals(parseReference('https://civitai.green/models/58390'), { source: 'civitai', modelId: 58390 })
  assertEquals(civitaiPageUrl('https://civitai.com/models/1811313?modelVersionId=3082662', true), 'https://civitai.red/models/1811313?modelVersionId=3082662')
  assertEquals(civitaiPageUrl('https://civitai.red/models/58390', false), 'https://civitai.com/models/58390')
  assertEquals(civitaiPageUrl('https://www.civitai.green/user/x', true), 'https://civitai.red/user/x')
  assertEquals(civitaiPageUrl('https://image.civitai.com/a/b/width=450/1.jpeg', true), 'https://image.civitai.com/a/b/width=450/1.jpeg', 'the CDN is shared')
  assertEquals(civitaiPageUrl('https://huggingface.co/stabilityai/sdxl-vae', true), 'https://huggingface.co/stabilityai/sdxl-vae')
})

test('ModelScope references: short, URL, and round-trip identity keys', () => {
  assertEquals(parseReference('ms:inclusionAI/Ming-Image-0.2-Design'), { source: 'modelscope', repo: 'inclusionAI/Ming-Image-0.2-Design' })
  assertEquals(parseReference('modelscope:inclusionAI/Ming-Image-0.2-Design@master:vae/ming_image_vae_bf16.safetensors'), {
    source: 'modelscope',
    repo: 'inclusionAI/Ming-Image-0.2-Design',
    revision: 'master',
    path: 'vae/ming_image_vae_bf16.safetensors',
  })
  assertEquals(parseReference('https://modelscope.cn/models/inclusionAI/Ming-Image-0.2-Design/files'), {
    source: 'modelscope',
    repo: 'inclusionAI/Ming-Image-0.2-Design',
  })
  assertEquals(parseReference('https://www.modelscope.cn/models/inclusionAI/Ming-Image-0.2-Design/resolve/master/config.json'), {
    source: 'modelscope',
    repo: 'inclusionAI/Ming-Image-0.2-Design',
    revision: 'master',
    path: 'config.json',
  })
  const printed = formatReference({ source: 'modelscope', repo: 'inclusionAI/Ming-Image-0.2-Design', revision: 'abc1234' })
  assertEquals(printed, 'modelscope:inclusionAI/Ming-Image-0.2-Design@abc1234')
  assertEquals(parseReference(printed), { source: 'modelscope', repo: 'inclusionAI/Ming-Image-0.2-Design', revision: 'abc1234' })
})

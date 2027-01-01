import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { toModelDetail, toResolution, toSearchHit } from '../src/mapping.ts'
import type { ModelScopeModel, ModelScopeRepoFile } from '../src/wire.ts'

const modelFixture: ModelScopeModel = {
  Path: 'inclusionAI',
  Name: 'Ming-Image-0.2-Design',
  Description: 'MIT-licensed design generator.',
  ReadMeContent: '# Ming-Image-0.2-Design\n\n![sample](assets/sample.png)\n',
  Downloads: 2337,
  Stars: 145,
  License: 'mit',
  Revision: 'master',
  BaseModel: [],
  Libraries: ['lora', 'safetensors', 'diffusers', 'pytorch'],
  Tags: ['text-to-image', 'graphic-design', 'rgba'],
  Tasks: [{ Name: 'text-to-image-synthesis' }],
  CreatedBy: 'williechai',
  CreatedTime: 1795690000,
  LastUpdatedTime: 1796132185,
  IsAccessible: 1,
}

const blobsFixture: ModelScopeRepoFile[] = [
  { Path: 'model_index.json', Name: 'model_index.json', Size: 420, Sha256: 'aa'.repeat(32), Type: 'blob', Revision: '7f495a3d6be7fc97f33b620ecfc9b7d93b7c3f7e', CommittedDate: 1795693162 },
  { Path: 'transformer/config.json', Name: 'config.json', Size: 512, Sha256: 'bb'.repeat(32), Type: 'blob', Revision: '7f495a3d6be7fc97f33b620ecfc9b7d93b7c3f7e', CommittedDate: 1795693162 },
  { Path: 'transformer/diffusion_pytorch_model.safetensors', Name: 'diffusion_pytorch_model.safetensors', Size: 12000, Sha256: 'cc'.repeat(32), Type: 'blob', Revision: '7f495a3d6be7fc97f33b620ecfc9b7d93b7c3f7e', CommittedDate: 1795693162 },
]

test('toSearchHit maps ModelScope fields and family claims', () => {
  const hit = toSearchHit(modelFixture)
  assertEquals(hit.source, 'modelscope')
  assertEquals(hit.id, 'inclusionAI/Ming-Image-0.2-Design')
  assertEquals(hit.family, 'ming-image-0.2')
  assertEquals(hit.kind, 'checkpoint')
  assertEquals(hit.modelscope.license, 'mit')
  assertEquals(hit.modelscope.gated, false)
  assertEquals(hit.stats?.downloads, 2337)
  assertEquals(hit.stats?.likes, 145)
})

test('toModelDetail picks latest commit SHA and builds ModelScope resolve URLs', () => {
  const detail = toModelDetail(modelFixture, blobsFixture)
  assertEquals(detail.source, 'modelscope')
  assertEquals(detail.url, 'https://modelscope.cn/models/inclusionAI/Ming-Image-0.2-Design')
  assertEquals(detail.versions[0].id, '7f495a3d6be7fc97f33b620ecfc9b7d93b7c3f7e')
  assertEquals(
    detail.versions[0].files[0].url,
    'https://modelscope.cn/models/inclusionAI/Ming-Image-0.2-Design/resolve/7f495a3d6be7fc97f33b620ecfc9b7d93b7c3f7e/model_index.json',
  )
  assertEquals(
    detail.versions[0].images[0].url,
    'https://modelscope.cn/models/inclusionAI/Ming-Image-0.2-Design/resolve/7f495a3d6be7fc97f33b620ecfc9b7d93b7c3f7e/assets/sample.png',
  )
})

test('toResolution emits modelscope SourceRef with requestedPath override', () => {
  const resolution = toResolution({
    repo: 'inclusionAI/Ming-Image-0.2-Design',
    commit: '7f495a3d6be7fc97f33b620ecfc9b7d93b7c3f7e',
    model: modelFixture,
    blobs: blobsFixture,
    requestedPath: 'transformer/diffusion_pytorch_model.safetensors',
  })
  assertEquals(resolution.source, {
    type: 'modelscope',
    repo: 'inclusionAI/Ming-Image-0.2-Design',
    commit: '7f495a3d6be7fc97f33b620ecfc9b7d93b7c3f7e',
    paths: ['transformer/diffusion_pytorch_model.safetensors'],
  })
  assertEquals(resolution.family, 'ming-image-0.2')
})

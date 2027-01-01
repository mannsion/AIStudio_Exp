import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { keysOfRef, referenceOf, sourceModelKey } from '../src/references.ts'
import { indexDownloadJobs, installedFor, installedForFiles, installedSourcesOf, statusOf } from '../src/status.ts'
import type { Job, JobState, RemoteFile } from '../src/types.ts'

let clock = 0
function job(ref: string, state: JobState, extra: Partial<Job> = {}): Job {
  clock += 1
  const at = new Date(Date.UTC(2026, 0, 1, 0, 0, clock)).toISOString()
  return {
    id: `job-${clock}`, type: 'download', state, title: ref, params: { ref, recordId: `r-${clock}` },
    progress: { stage: state === 'running' ? 'downloading' : 'queued', bytesDone: 0, bytesTotal: 100, filesDone: 0, filesTotal: 1, speed: 0, eta: null },
    modelIds: [], createdAt: at, ...(state === 'done' || state === 'failed' || state === 'cancelled' ? { finishedAt: at } : {}), ...extra,
  }
}

test('source keys: search hits, job refs and installed records agree on one identity', () => {
  assertEquals(sourceModelKey('civitai', '376130'), 'civitai:376130')
  assertEquals(sourceModelKey('hf', 'Comfy-Org/Qwen-Image-2.1'), 'hf:comfy-org/qwen-image-2.1')
  assertEquals(keysOfRef('civitai:376130@2940478'), { model: 'civitai:376130', version: 'civitai:376130@2940478' })
  assertEquals(keysOfRef('hf:Comfy-Org/Qwen-Image-2.1@abc123'), { model: 'hf:comfy-org/qwen-image-2.1', version: 'hf:comfy-org/qwen-image-2.1@abc123' })
  assertEquals(keysOfRef('hf:Comfy-Org/Qwen-Image-2.1:split_files/vae.safetensors'), { model: 'hf:comfy-org/qwen-image-2.1' }, 'a path is not a version')
  assertEquals(keysOfRef('https://civitai.com/models/376130?modelVersionId=2940478'), { model: 'civitai:376130', version: 'civitai:376130@2940478' })
  assertEquals(keysOfRef('https://civitai.com/model-versions/2940478'), null, 'no model id until resolved')
  assertEquals(keysOfRef('not a reference'), null)
  const civitai = referenceOf({ type: 'civitai', modelId: 376130, versionId: 2940478 })
  assertEquals(civitai, 'civitai:376130@2940478')
  assertEquals(keysOfRef(referenceOf({ type: 'hf', repo: 'Org/Repo', commit: 'c0ffee', paths: ['a.safetensors'] })), { model: 'hf:org/repo', version: 'hf:org/repo@c0ffee' })
})

test('installed sources: records grouped by model and version key', () => {
  const installed = installedSourcesOf([
    { id: 'a', sourceRef: 'civitai:1@10' },
    { id: 'b', sourceRef: 'civitai:1@11' },
    { id: 'c', sourceRef: 'hf:Org/Repo@c0ffee' },
    { id: 'd', sourceRef: 'https://example.com/model.safetensors' },
  ])
  assertEquals(installed.models, { 'civitai:1': ['a', 'b'], 'hf:org/repo': ['c'] })
  assertEquals(installed.versions['civitai:1@11'], ['b'])
  assertEquals(installedFor({ model: 'civitai:1' }, installed), ['a', 'b'])
  assertEquals(installedFor({ model: 'civitai:1', version: 'civitai:1@12' }, installed), [])
  assertEquals(installedFor({ model: 'civitai:1' }, undefined), [])
})

test('status: nothing known is available; installed records make it installed', () => {
  const none = indexDownloadJobs([])
  assertEquals(statusOf({ model: 'civitai:1' }, none), { state: 'available' })
  assertEquals(statusOf({ model: 'civitai:1' }, none, ['rec']), { state: 'installed', modelIds: ['rec'] })
})

test('status: a version follows its own job; the model card follows any of its versions', () => {
  const running = job('civitai:1@10', 'running')
  const index = indexDownloadJobs([running, job('civitai:2@20', 'queued')])
  assertEquals(statusOf({ model: 'civitai:1', version: 'civitai:1@10' }, index), { state: 'downloading', job: running })
  assertEquals(statusOf({ model: 'civitai:1', version: 'civitai:1@11' }, index), { state: 'available' }, 'another version is not downloading')
  assertEquals(statusOf({ model: 'civitai:1' }, index).state, 'downloading')
  assertEquals(statusOf({ model: 'civitai:2' }, index).state, 'queued')
})

test('status: work in progress wins over installed and over older jobs; running before queued before paused', () => {
  const paused = job('civitai:1@10', 'paused')
  const queued = job('civitai:1@10', 'queued')
  const running = job('civitai:1@10', 'running')
  const target = { model: 'civitai:1', version: 'civitai:1@10' }
  assertEquals(statusOf(target, indexDownloadJobs([paused, queued, running]), ['rec']).state, 'downloading')
  assertEquals(statusOf(target, indexDownloadJobs([paused, queued])).state, 'queued')
  assertEquals(statusOf(target, indexDownloadJobs([paused]), ['rec']), { state: 'paused', job: paused })
})

test('status: the newest finished job decides once nothing is in progress', () => {
  const target = { model: 'civitai:1', version: 'civitai:1@10' }
  const failed = job('civitai:1@10', 'failed', { error: 'Early access' })
  assertEquals(statusOf(target, indexDownloadJobs([failed])), { state: 'failed', job: failed })
  assertEquals(statusOf(target, indexDownloadJobs([failed]), ['rec']).state, 'installed', 'installed later by another job')
  const cancelled = job('civitai:1@10', 'cancelled')
  assertEquals(statusOf(target, indexDownloadJobs([failed, cancelled])).state, 'available', 'cancelled after the failure')
  const done = job('civitai:1@10', 'done')
  assertEquals(statusOf(target, indexDownloadJobs([done])).state, 'available', 'done, then removed from the library')
})

test('status: a job for a ref without a version counts for the latest version only; other job types are ignored', () => {
  const unpinned = job('hf:Org/Repo', 'running')
  const verify: Job = { ...job('hf:Org/Repo@c0ffee', 'running'), type: 'verify' }
  const index = indexDownloadJobs([unpinned, verify])
  assertEquals(statusOf({ model: 'hf:org/repo', version: 'hf:org/repo@c0ffee', latest: true }, index).state, 'downloading')
  assertEquals(statusOf({ model: 'hf:org/repo', version: 'hf:org/repo@old' }, index).state, 'available')
  assertEquals(index.byVersion.size, 0, 'the verify job is not a download')
})

test('installed for a file selection: every hashed selected file must be in the library', () => {
  const file = (path: string, sha256: string | null): RemoteFile => ({ path, name: path, size: 1, sha256, format: 'safetensors', url: `https://huggingface.co/${path}` })
  const files = [file('vae.safetensors', 'a'.repeat(64)), file('unet.safetensors', 'b'.repeat(64)), file('config.json', null)]
  assertEquals(installedForFiles(files, ['vae.safetensors', 'config.json'], { 'vae.safetensors': 'rec1' }), ['rec1'], 'unhashed files do not count')
  assertEquals(installedForFiles(files, ['vae.safetensors', 'unet.safetensors'], { 'vae.safetensors': 'rec1' }), [], 'one selected file still missing')
  assertEquals(installedForFiles(files, ['vae.safetensors', 'unet.safetensors'], { 'vae.safetensors': 'rec1', 'unet.safetensors': 'rec1' }), ['rec1'])
  assertEquals(installedForFiles(files, ['config.json'], {}), undefined, 'nothing hashed: the preview cannot tell')
})

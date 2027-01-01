import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { selectCivitaiFiles } from '../mod.ts'
import type { RemoteFile } from '../../core/mod.ts'

function file(partial: Partial<RemoteFile> & { path: string }): RemoteFile {
  return {
    name: partial.path, size: 1000, sha256: null, format: 'safetensors', url: `https://x/${partial.path}`, ...partial,
  }
}

test('selectCivitaiFiles: prefers safetensors over pickle', () => {
  const files = [file({ path: 'a.ckpt', format: 'pickle' }), file({ path: 'b.safetensors', format: 'safetensors' })]
  assertEquals(selectCivitaiFiles(files), ['b.safetensors'])
})

test('selectCivitaiFiles: never selects a pickle format when it is the only option', () => {
  const files = [file({ path: 'a.ckpt', format: 'pickle' })]
  assertEquals(selectCivitaiFiles(files), [])
})

test('selectCivitaiFiles: excludes files that failed pickle/virus scan', () => {
  const files = [
    file({ path: 'bad.safetensors', pickleScan: 'Danger' }),
    file({ path: 'good.safetensors', pickleScan: 'Success', virusScan: 'Success' }),
  ]
  assertEquals(selectCivitaiFiles(files), ['good.safetensors'])
})

test('selectCivitaiFiles: prefers the primary file among equals', () => {
  const files = [
    file({ path: 'secondary.safetensors', primary: false }),
    file({ path: 'main.safetensors', primary: true }),
  ]
  assertEquals(selectCivitaiFiles(files), ['main.safetensors'])
})

test('selectCivitaiFiles: prefers pruned over full', () => {
  const files = [
    file({ path: 'full.safetensors', sizeTag: 'full' }),
    file({ path: 'pruned.safetensors', sizeTag: 'pruned' }),
  ]
  assertEquals(selectCivitaiFiles(files), ['pruned.safetensors'])
})

test('selectCivitaiFiles: empty input gives no selection', () => {
  assertEquals(selectCivitaiFiles([]), [])
})

import { tmpdir } from 'node:os'
import { test } from 'bun:test'
import { lstat, mkdir, mkdtemp, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { createFolderStore } from '../../src/server/storage/folder-store.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const enc = (text: string) => new TextEncoder().encode(text)
const dec = (bytes: Uint8Array | null) => bytes ? new TextDecoder().decode(bytes) : null

async function withStore(run: (dir: string, store: ReturnType<typeof createFolderStore>, changes: string[][]) => Promise<void>, options: { privatePrefixes?: string[] } = {}) {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-folder-'))
  try {
    const changes: string[][] = []
    await run(dir, createFolderStore(join(dir, 'store'), { id: 't', onChange: (paths) => changes.push(paths), ...options }), changes)
  } finally { await rm(dir, { recursive: true, force: true }) }
}

test('folder store writes atomically, lists with types, hides its bookkeeping, and bumps the revision', async () => {
  await withStore(async (dir, store, changes) => {
    assert(await store.read('a.json', 100) === null)
    assert(await store.revision!() === 0)
    await store.write('docs/a.json', enc('{"a":1}'), 'application/json', 100)
    await store.write('media/x.png', enc('png'), 'image/png', 100)
    await store.write('w.safetensors', enc('w'), 'x', 100)
    assert(dec(await store.read('docs/a.json', 100)) === '{"a":1}')
    const revision = await store.revision!()
    assert(revision === 3)
    await writeFile(join(dir, 'store', 'docs', '.stray.tmp'), 'x')
    const files = await store.list('')
    assert(files.map((file) => file.path).join() === 'docs/a.json,media/x.png,w.safetensors', files.map((file) => file.path).join())
    assert(files[0].type === 'application/json' && files[1].type === 'image/png' && files[2].type === 'application/octet-stream')
    assert((await store.list('docs')).length === 1)
    assert(await store.remove('docs', false) === 0)
    assert(await store.remove('docs', true) === 1)
    assert(await store.revision!() === revision + 1)
    assert(changes.length === 4 && changes[0][0] === 'docs/a.json')
    assert(Number((await readFile(join(dir, 'store', '.aistudio', 'revision'), 'utf8')).trim()) === revision + 1)
    for (const bad of ['../x', '.aistudio/revision']) {
      let failed = false
      try { await store.write(bad, enc('x'), 'x', 10) } catch { failed = true }
      assert(failed, bad)
    }
    let big = false
    try { await store.write('big', enc('0123456789'), 'x', 5) } catch { big = true }
    assert(big)
  })
})

test('folder store apply is all-or-nothing and a leftover journal is replayed on first use', async () => {
  await withStore(async (dir, store) => {
    await store.write('keep.txt', enc('1'), 'text/plain', 10)
    await store.write('gone.txt', enc('1'), 'text/plain', 10)
    await store.apply!([
      { path: 'keep.txt', bytes: enc('2'), type: 'text/plain', maxBytes: 10 },
      { path: 'new/n.txt', bytes: enc('3'), type: 'text/plain', maxBytes: 10 },
      { path: 'gone.txt', bytes: null, type: 'text/plain', maxBytes: 10 },
    ])
    assert(dec(await store.read('keep.txt', 10)) === '2' && dec(await store.read('new/n.txt', 10)) === '3' && await store.read('gone.txt', 10) === null)
    let failed = false
    try {
      await store.apply!([{ path: 'keep.txt', bytes: enc('9'), type: 'x', maxBytes: 10 }, { path: 'over.txt', bytes: enc('0123456789'), type: 'x', maxBytes: 3 }])
    } catch { failed = true }
    assert(failed && dec(await store.read('keep.txt', 10)) === '2', 'a failed batch changes nothing')
    assert((await store.list('')).every((file) => !file.path.endsWith('.tmp')))

    // A crash after the journal was written: temp files exist, nothing renamed yet.
    const root = join(dir, 'crash')
    await mkdir(join(root, '.aistudio'), { recursive: true })
    await writeFile(join(root, '.a.1.tmp'), 'A')
    await writeFile(join(root, 'b.txt'), 'old')
    await writeFile(join(root, '.aistudio', 'journal.json'), JSON.stringify({ version: 1, ops: [{ path: 'a.txt', temp: '.a.1.tmp' }, { path: 'b.txt' }] }))
    const second = createFolderStore(root, { id: 'c' })
    assert(dec(await second.read('a.txt', 10)) === 'A' && await second.read('b.txt', 10) === null)
    assert(await stat(join(root, '.aistudio', 'journal.json')).then(() => false, () => true), 'the journal is removed')
  })
})

test('folder store streams ranges and writes from a stream within the limit', async () => {
  await withStore(async (_dir, store) => {
    const written = await store.writeFrom!('v/clip.mp4', new Blob(['0123456789']).stream(), 'video/mp4', 100)
    assert(written === 10)
    assert((await store.stat!('v/clip.mp4'))?.size === 10 && await store.stat!('v/none.mp4') === null)
    const text = async (stream: ReadableStream<Uint8Array> | null) => stream ? await new Response(stream).text() : null
    assert(await text((await store.openRead!('v/clip.mp4'))) === '0123456789')
    assert(await text(await store.openRead!('v/clip.mp4', { start: 2, end: 4 })) === '234')
    assert(await text(await store.openRead!('v/clip.mp4', { start: 7 })) === '789')
    assert(await text(await store.openRead!('v/clip.mp4', { start: 8, end: 99 })) === '89')
    assert(await store.openRead!('v/none.mp4') === null)
    let over = false
    try { await store.writeFrom!('v/big.mp4', new Blob(['0123456789']).stream(), 'video/mp4', 5) } catch { over = true }
    assert(over && await store.stat!('v/big.mp4') === null)
    assert((await store.list('v')).length === 1, 'no temp left behind')
  })
})

test('folder store keeps private files at 0600 and refuses symlinks inside, but allows a symlinked root', async () => {
  await withStore(async (dir, store) => {
    await store.write('private/secrets.json', enc('{}'), 'application/json', 100)
    await store.write('public.json', enc('{}'), 'application/json', 100)
    if ((process.platform === 'win32' ? 'windows' : process.platform) !== 'windows') {
      assert(((await stat(join(dir, 'store', 'private', 'secrets.json'))).mode! & 0o777) === 0o600)
      const outside = join(dir, 'outside')
      await mkdir(outside)
      await writeFile(join(outside, 'secret.txt'), 'x')
      await symlink(outside, join(dir, 'store', 'link'))
      await symlink(join(outside, 'secret.txt'), join(dir, 'store', 'file-link.txt'))
      for (const action of [() => store.read('link/secret.txt', 10), () => store.write('link/new.txt', enc('x'), 'x', 10), () => store.read('file-link.txt', 10)]) {
        let failed = false
        try { await action() } catch { failed = true }
        assert(failed)
      }
      assert((await store.list('')).every((file) => !file.path.startsWith('link') && file.path !== 'file-link.txt'))
      await symlink(join(dir, 'store'), join(dir, 'root-link'))
      assert((await lstat(join(dir, 'root-link'))).isSymbolicLink())
      const viaLink = createFolderStore(join(dir, 'root-link'), { id: 'l' })
      assert(dec(await viaLink.read('public.json', 10)) === '{}')
      await viaLink.write('more.json', enc('1'), 'x', 10)
      assert(dec(await store.read('more.json', 10)) === '1')
    }
  }, { privatePrefixes: ['private/'] })
})

test('folder store external changes bump the revision and emit; own writes are recognised', async () => {
  await withStore(async (_dir, store, changes) => {
    await store.write('a.json', enc('1'), 'x', 10)
    assert(store.isOwnWrite('a.json') && !store.isOwnWrite('b.json'))
    const before = await store.revision!()
    await store.external(['b.json'])
    assert(await store.revision!() === before + 1 && changes.at(-1)![0] === 'b.json')
  })
})

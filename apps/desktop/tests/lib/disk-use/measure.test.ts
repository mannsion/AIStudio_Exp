import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { link, mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { createRealFs } from '../../../src/server/disk-use/fs.ts'
import { findNode, measureTree, type MeasureFs } from '../../../src/lib/disk-use/measure.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function same(actual: unknown, expected: unknown) {
  assert(actual === expected, `expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}

async function fixture(work: (dir: string) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'disk-use-'))
  try { await work(dir) } finally { await rm(dir, { recursive: true, force: true }) }
}
const measure = (dir: string, depth = 3) => measureTree(createRealFs(), dir, { depth, seen: new Set() })

test('measure counts allocated blocks of every file and folder, and a hard link once', async () => {
  await fixture(async (dir) => {
    await mkdir(`${dir}/a/deep`, { recursive: true })
    await writeFile(`${dir}/a/one.bin`, new Uint8Array(100_000))
    await writeFile(`${dir}/a/deep/two.bin`, new Uint8Array(5_000))
    await writeFile(`${dir}/tiny.txt`, 'x', 'utf8')
    const before = await measure(dir)
    await link(`${dir}/a/one.bin`, `${dir}/linked.bin`)
    const after = await measure(dir)
    same(after.bytes, before.bytes)
    // the second name is another entry of the folder, not another file's worth of blocks
    assert(after.files === before.files)
    const a = findNode([after], `${dir}/a`)
    assert(a && a.bytes >= 105_000, 'the folder holds its files')
    // allocated, not logical: a one-byte file takes a whole block
    const tiny = findNode([after], `${dir}/tiny.txt`)
    assert(tiny && tiny.bytes >= 512 && tiny.bytes % 512 === 0)
  })
})

test('measure agrees with du on the same tree', async () => {
  await fixture(async (dir) => {
    await mkdir(`${dir}/x/y`, { recursive: true })
    await writeFile(`${dir}/x/y/big.bin`, new Uint8Array(300_000))
    await writeFile(`${dir}/x/small.bin`, new Uint8Array(10))
    await link(`${dir}/x/y/big.bin`, `${dir}/x/again.bin`)
    await symlink('/nonexistent-target', `${dir}/x/dangling`)
    let stdout: string
    let code: number
    try {
      const proc = Bun.spawn(['du', '-s', '--block-size=1', dir], { stdout: 'pipe', stderr: 'ignore' })
      ;[stdout, code] = await Promise.all([new Response(proc.stdout).text(), proc.exited])
    } catch { return }
    if (code !== 0) return
    same((await measure(dir)).bytes, Number(stdout.split(/\s/)[0]))
  })
})

test('measure keeps nodes only to the asked depth but counts everything below', async () => {
  await fixture(async (dir) => {
    await mkdir(`${dir}/a/b/c`, { recursive: true })
    await writeFile(`${dir}/a/b/c/f.bin`, new Uint8Array(20_000))
    const shallow = await measure(dir, 1)
    same(shallow.children?.length, 1)
    same(shallow.children?.[0]?.children, undefined)
    const deep = await measure(dir, 4)
    same(shallow.bytes, deep.bytes)
    assert(findNode([deep], `${dir}/a/b/c/f.bin`))
    same(findNode([shallow], `${dir}/a/b/c/f.bin`), null)
  })
})

test('measure does not follow links and survives entries it cannot read', async () => {
  await fixture(async (dir) => {
    await mkdir(`${dir}/real`)
    await writeFile(`${dir}/real/f.bin`, new Uint8Array(50_000))
    await symlink(`${dir}/real`, `${dir}/link`)
    const plain = await measure(dir)
    const link = findNode([plain], `${dir}/link`)
    assert(link && !link.directory && link.bytes < 50_000, 'a link counts itself only')
  })
  const broken: MeasureFs = {
    stat: (path) => path.endsWith('bad') ? Promise.reject(new Error('EACCES')) : Promise.resolve({ id: path, bytes: path === '/r' ? 4096 : 512, directory: path === '/r', linked: false }),
    list: () => Promise.resolve(['ok', 'bad']),
  }
  const node = await measureTree(broken, '/r', { depth: 1, seen: new Set() })
  same(node.bytes, 4096 + 512)
  same(node.unreadable, 1)
})

test('findNode finds the tree itself, a kept descendant, and nothing outside', () => {
  const tree = { name: 'r', path: '/r', bytes: 3, files: 3, unreadable: 0, directory: true, children: [{ name: 'a', path: '/r/a', bytes: 1, files: 1, unreadable: 0, directory: true }] }
  same(findNode([tree], '/r')?.bytes, 3)
  same(findNode([tree], '/r/a')?.bytes, 1)
  same(findNode([tree], '/r/b'), null)
  same(findNode([tree], '/rr/a'), null)
})

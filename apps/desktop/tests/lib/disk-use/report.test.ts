import { test } from 'bun:test'
import type { DiskNode } from '../../../src/lib/disk-use/measure.ts'
import { buildDiskReport, foldersToMeasure, type WorkspaceInput } from '../../../src/lib/disk-use/report.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function same(actual: unknown, expected: unknown) {
  assert(JSON.stringify(actual) === JSON.stringify(expected), `expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}

const node = (path: string, bytes: number, children?: DiskNode[], directory = true): DiskNode =>
  ({ name: path.split('/').pop()!, path, bytes, files: 1, unreadable: 0, directory, ...(children ? { children } : {}) })

const roots = [
  { prefix: 'characters/', area: 'images' as const, plugin: 'Characters' },
  { prefix: 'scratch/', area: 'images' as const, plugin: 'Image' },
  { prefix: 'video/', area: 'videos' as const, plugin: 'Video' },
]
const ws = (id: string, folder: string, images: string | null = null, state: 'ready' | 'unavailable' = 'ready'): WorkspaceInput =>
  ({ id, name: id, state, problem: state === 'ready' ? null : `cannot read ${folder}`, paths: { folder, images, videos: null } })

test('folders to measure: the root, and only what the root does not already hold', () => {
  const list = foldersToMeasure({ root: '/s', workspaces: '/s/workspaces' }, [ws('a', '/s/workspaces/a'), ws('b', '/elsewhere/b', '/media/imgs'), ws('c', '/gone', null, 'unavailable')])
  same(list, ['/s', '/media/imgs', '/elsewhere/b'])
})

test('the report names folders by their plugin, lists characters with sizes and flags unregistered folders', () => {
  const tree = node('/s', 1000, [
    node('/s/backups', 10, [node('/s/backups/old', 10)]),
    node('/s/global', 50, [node('/s/global/private', 4), node('/s/global/state', 46)]),
    node('/s/workspaces', 900, [
      node('/s/workspaces/a', 700, [
        node('/s/workspaces/a/characters', 600, [node('/s/workspaces/a/characters/c1', 400), node('/s/workspaces/a/characters/c2', 200)]),
        node('/s/workspaces/a/modeling', 90), node('/s/workspaces/a/ui', 10),
      ]),
      node('/s/workspaces/stray', 200),
    ]),
  ])
  const report = buildDiskReport({
    measuredAt: 1, durationMs: 2, disk: null, paths: { root: '/s', workspaces: '/s/workspaces' }, workspaces: [ws('a', '/s/workspaces/a')], roots,
    entries: [{ prefix: 'characters/', area: 'images', noun: 'character', byWorkspace: { a: [
      { id: 'c1', name: 'One', status: 'finished', folder: 'characters/c1' }, { id: 'c2', name: 'Two', status: 'in-progress', folder: 'characters/c2' },
      { id: '../x', name: 'Bad', status: 'unfinished', folder: 'characters/../x' }] } }],
    trees: [tree], former: [],
  })
  same(report.rootBytes, 1000)
  same(report.rootRows.map((row) => row.label), ['Workspaces', 'Settings, state and credentials', 'Backups'])
  same(report.globalRows.find((row) => row.path === '/s/global/private')?.label, 'Credentials')
  const a = report.workspaces[0]!
  same(a.bytes, 700)
  assert(a.rows.some((row) => row.label.startsWith('Characters:') && row.bytes === 600))
  assert(a.rows.some((row) => row.label === 'modeling' && row.detail?.includes('No installed plugin')))
  same(a.characters.map((c) => [c.id, c.bytes, c.status]), [['c1', 400, 'finished'], ['c2', 200, 'in-progress']])
  assert(a.characters[0]!.warning && !a.characters[0]!.blocked)
  assert(a.characters[1]!.blocked && !a.characters[1]!.warning)
  same(report.unregistered.map((row) => [row.label, row.bytes]), [['stray', 200]])
})

test('areas placed outside the workspace add to its total and name their folders', () => {
  const trees = [
    node('/e/b', 100, [node('/e/b/ui', 100)]),
    node('/media/imgs', 300, [node('/media/imgs/characters', 300, [node('/media/imgs/characters/z', 300)])]),
  ]
  const report = buildDiskReport({
    measuredAt: 1, durationMs: 2, disk: null, paths: { root: '/s', workspaces: '/s/workspaces' }, workspaces: [ws('b', '/e/b', '/media/imgs'), ws('u', '/gone', null, 'unavailable')], roots,
    entries: [{ prefix: 'characters/', area: 'images', noun: 'character', byWorkspace: { b: [{ id: 'z', name: 'Z', status: 'unfinished', folder: 'characters/z' }] } }], trees, former: [{ node: node('/data/aistudio.old-1', 77), reason: 'renamed' }],
  })
  const b = report.workspaces[0]!
  same(b.bytes, 400)
  assert(b.rows.some((row) => row.detail?.includes('in the images folder')))
  same(b.characters[0]!.path, '/media/imgs/characters/z')
  same(b.characters[0]!.bytes, 300)
  same(report.workspaces[1]!.state, 'unavailable')
  same(report.workspaces[1]!.bytes, 0)
  same(report.formerRoots, [{ path: '/data/aistudio.old-1', bytes: 77, files: 1, reason: 'renamed' }])
})

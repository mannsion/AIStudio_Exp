import { test } from 'bun:test'
import { checkFormerRoot, formerRootSearch, freedTotal, groupImages, oldRootNames, planImageRemoval, validEntryFolder, entryRemoval, vanishedFormerRoots } from '../../../src/lib/disk-use/plan.ts'
import { isInside, norm } from '../../../src/lib/disk-use/paths.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function same(actual: unknown, expected: unknown) {
  assert(JSON.stringify(actual) === JSON.stringify(expected), `expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}

const image = (id: string, tags: string[], uniqueSize: number, createdAt = '2026-01-01T00:00:00Z', blocked: string | null = null) =>
  ({ id, tags, createdAt, size: uniqueSize * 2, uniqueSize, sharedSize: uniqueSize, containers: [], inUse: false, blocked })

test('paths: inside means equal or below, by whole segments', () => {
  assert(isInside('/a/b', '/a'))
  assert(isInside('/a', '/a/'))
  assert(!isInside('/ab', '/a'))
  assert(isInside('/x', '/'))
  same(norm('C:\\x\\y\\'), 'C:/x/y')
})

test('image removal: the bytes go with the last tag, and only when every tag of the image is selected', () => {
  const images = [image('a', ['aistudio-anatomy:local', 'aistudio-anatomy:before-int1'], 100), image('b', ['aistudio-anatomy:before-int2'], 40)]
  same(planImageRemoval(images, ['aistudio-anatomy:before-int1']).map((item) => item.freed), [0])
  same(planImageRemoval(images, ['aistudio-anatomy:before-int1'])[0]!.kept?.includes('aistudio-anatomy:local'), true)
  const both = planImageRemoval(images, ['aistudio-anatomy:local', 'aistudio-anatomy:before-int1', 'aistudio-anatomy:before-int2'])
  same(both.map((item) => item.freed), [0, 100, 40])
  same(freedTotal(both), 140)
  same(planImageRemoval(images, ['nope:1'])[0]!.freed, 0)
})

test('images group by repository, biggest first, newest tag first inside', () => {
  const images = [
    image('a', ['aistudio-anatomy:before-int1'], 100, '2026-01-01T00:00:00Z'),
    image('b', ['aistudio-anatomy:before-int2'], 100, '2026-02-01T00:00:00Z'),
    image('c', ['registry:5000/weightroom:local'], 30),
  ]
  const groups = groupImages(images)
  same(groups.map((group) => group.repository), ['aistudio-anatomy', 'registry:5000/weightroom'])
  same(groups[0]!.images.map((row) => row.tags[0]!.tag), ['before-int2', 'before-int1'])
  same(groups[0]!.total, 200)
  same(groups[1]!.images[0]!.tags[0]!.tag, 'local')
})

test('an entry folder must be exactly the plugin root plus one safe id', () => {
  assert(validEntryFolder('characters/', 'abc-1', 'characters/abc-1'))
  assert(!validEntryFolder('characters/', 'abc', 'characters/abc/x'))
  assert(!validEntryFolder('characters/', '..', 'characters/..'))
  assert(!validEntryFolder('characters/', 'a/b', 'characters/a/b'))
  assert(!validEntryFolder('characters/', 'abc', 'other/abc'))
})

test('status decides whether an entry may go: working ones never, finished ones with a warning', () => {
  assert(entryRemoval('in-progress', 'character').blocked)
  assert(entryRemoval('finished', 'character').warning)
  same(entryRemoval('unfinished', 'character').blocked, null)
  same(entryRemoval('unfinished', 'character').warning, null)
})

test('former roots: neighbours named <root>.old-* and the root a workspace folder says it came from', () => {
  const search = formerRootSearch({ root: '/home/u/.local/share/aistudio', defaultRoot: '/home/u/.local/share/aistudio', pendingRoot: null, workspaceFolders: ['/data/aistudio/workspaces/main', '/home/u/.local/share/aistudio/workspaces/x', '/elsewhere/ws'] })
  same(search.direct, ['/data/aistudio'])
  assert(search.parents.includes('/data') && search.parents.includes('/home/u/.local/share'))
  same(search.names, ['aistudio'])
  same(oldRootNames(['aistudio', 'aistudio.old-2026-11-19', 'aistudio.old-', 'other.old-1', 'aistudio2'], search.names), ['aistudio.old-2026-11-19'])
})

test('a former root is removable only with the storage layout, away from the current root and anything in use', () => {
  const ok = { candidate: '/data/aistudio.old-1', root: '/home/u/.local/share/aistudio', inUse: ['/home/u/.local/share/aistudio/workspaces/main'], hasGlobal: true, hasWorkspaces: true }
  same(checkFormerRoot(ok).ok, true)
  assert(!checkFormerRoot({ ...ok, candidate: ok.root }).ok, 'not the current root')
  assert(!checkFormerRoot({ ...ok, candidate: '/home/u/.local/share' }).ok, 'not a folder that holds the root')
  assert(!checkFormerRoot({ ...ok, candidate: `${ok.root}/old` }).ok, 'not inside the root')
  assert(!checkFormerRoot({ ...ok, hasGlobal: false }).ok, 'needs global/')
  assert(!checkFormerRoot({ ...ok, hasWorkspaces: false }).ok, 'needs workspaces/')
  assert(!checkFormerRoot({ ...ok, isSymlink: true }).ok, 'not a link')
  assert(!checkFormerRoot({ ...ok, candidate: '/' }).ok, 'not the file system root')
  assert(!checkFormerRoot({ ...ok, inUse: ['/data/aistudio.old-1/workspaces/main'] }).ok, 'not while a workspace in use is inside')
})

test('former roots: a recorded root is found itself and by its renamed neighbours', () => {
  const search = formerRootSearch({ root: '/home/u/.local/share/aistudio', defaultRoot: '/home/u/.local/share/aistudio', pendingRoot: null, workspaceFolders: [], formerRoots: ['/data/aistudio', '/home/u/.local/share/aistudio'] })
  same(search.direct, ['/data/aistudio'])
  assert(search.parents.includes('/data'))
  same(oldRootNames(['aistudio.old-2026-11-19'], search.names), ['aistudio.old-2026-11-19'])
})

test('former roots: a recorded root with nothing left of it is dropped; a renamed copy keeps it', () => {
  same(vanishedFormerRoots(['/data/aistudio', '/old/root'], ['/data/aistudio.old-2026-11-19']), ['/old/root'])
  same(vanishedFormerRoots(['/data/aistudio'], ['/data/aistudio']), [])
  same(vanishedFormerRoots(['/data/aistudio'], ['/data/aistudio2', '/elsewhere/aistudio.old-1']), ['/data/aistudio'])
})

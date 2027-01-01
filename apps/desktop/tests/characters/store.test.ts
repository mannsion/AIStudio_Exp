import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import type { Character, Run } from '../../src/plugins/characters/contracts/types.ts'
import { newCharacter, parseCharacter, removalBlock, summarize, withBrief, withoutRun } from '../../src/plugins/characters/domain/character.ts'
import { parseRange, routedPath } from '../../src/plugins/characters/server/files.ts'
import { characterFile, createCharactersStore, journalFile, runFilePath } from '../../src/plugins/characters/server/store.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'

function assert(value: unknown, message: string): asserts value { if (!value) throw new Error(message) }
function equal<T>(actual: T, expected: T, message: string) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(`${message}: ${JSON.stringify(actual)} !== ${JSON.stringify(expected)}`)
}
function throws(fn: () => unknown, pattern: RegExp, message: string) {
  try { fn() } catch (error) { if (pattern.test((error as Error).message)) return; throw new Error(`${message}: ${(error as Error).message}`) }
  throw new Error(`${message}: did not throw`)
}

const run = (id: string, stage: Run['stage'], status: Run['status'], extra: Partial<Run> = {}): Run => ({
  id, stage, status, by: 'user', createdAt: 1, startedAt: 1, endedAt: 2, params: {}, from: {}, steps: [], files: [], metrics: [], gates: [], error: null, ...extra,
})

test('a character round-trips through the store, lists with its badges and thumbnail, and journals', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'characters-store-'))
  try {
    const source = createDiskFileStore(dir)
    const store = createCharactersStore(source)
    const created = await store.create(newCharacter('c1', 'Yuki', { description: 'an anime woman', heightCm: 162 }, 10))
    equal(created.brief, { description: 'an anime woman', heightCm: 162, adult: true, style: '', engine: '', plan: 'human' }, 'the brief')
    const look = { path: 'look.png', kind: 'image' as const, role: 'look', label: 'Contact sheet', bytes: 4, layer: null, view: null }
    const updated = await store.update('c1', (c) => ({
      ...c, stages: { ...c.stages, skeleton: { runs: [run('r1', 'skeleton', 'done', { files: [look], endedAt: 50 })], picked: 'r1' }, skin: { runs: [run('r2', 'skin', 'running')], picked: null } },
    }), 99)
    equal(updated.updatedAt, 99, 'updated time')
    equal(await store.get('c1'), updated, 'read back the same')
    const [summary] = await store.list()
    equal(summary.stages.skeleton, 'done', 'skeleton done')
    equal(summary.stages.skin, 'running', 'skin running')
    equal(summary.stages.design, 'empty', 'design empty')
    equal(summary.thumbnail, { characterId: 'c1', stage: 'skeleton', runId: 'r1', path: 'look.png' }, 'the newest look is the thumbnail')
    await store.journal('c1', { by: 'user', action: 'character.created' })
    const journal = new TextDecoder().decode(await readFile(`${dir}/${journalFile('c1')}`).then((b) => new Uint8Array(b)))
    assert(journal.includes('"action":"character.created"'), 'the journal has the line')
    await store.writeRunFile('c1', 'skeleton', 'r1', 'look.png', new Uint8Array([1, 2, 3, 4]), 'image/png')
    equal([...(await store.readRunFile('c1', 'skeleton', 'r1', 'look.png'))!], [1, 2, 3, 4], 'a run file')
    // a record that is not a character is left out of the list and refused in words
    await mkdir(`${dir}/characters/c2`, { recursive: true })
    await writeFile(`${dir}/${characterFile('c2')}`, JSON.stringify({ id: 'c2', name: 'Broken' }), 'utf8')
    equal((await store.list()).map((item) => item.id), ['c1'], 'the broken one is left out')
    let message = ''
    try { await store.get('c2') } catch (error) { message = (error as Error).message }
    assert(/cannot be read/.test(message), `refused in words: ${message}`)
    await store.remove('c1')
    equal(await store.read('c1'), null, 'removed')
  } finally { await rm(dir, { recursive: true, force: true }) }
})

test('structural checks: a stage missing from an older record is added, a bad run is refused', () => {
  const character = newCharacter('c1', 'A', {}, 1)
  throws(() => withBrief(character.brief, { heightCm: 10 }), /height/, 'too short')
  const older = structuredClone(character) as unknown as { stages: Record<string, unknown> }
  delete older.stages.rig
  const parsed = parseCharacter(older)
  assert(parsed.ok && parsed.character.stages.rig.runs.length === 0, 'rig added empty')
  const bad = structuredClone(character) as Character
  bad.stages.skin.runs.push({ ...run('r', 'skeleton', 'done') })
  const refused = parseCharacter(bad)
  assert(!refused.ok && /skin/.test(refused.reason), 'a run filed under the wrong stage is refused')
})

test('staleness, removal and picks follow what each run was made from', () => {
  const base = newCharacter('c1', 'A', {}, 1)
  const character: Character = {
    ...base,
    stages: {
      ...base.stages,
      skeleton: { runs: [run('s1', 'skeleton', 'done'), run('s2', 'skeleton', 'done')], picked: 's1' },
      skin: { runs: [run('k1', 'skin', 'done', { from: { skeleton: 's1', flesh: 'f1' } })], picked: 'k1' },
      flesh: { runs: [run('f1', 'flesh', 'done', { from: { skeleton: 's1' } })], picked: 'f1' },
    },
  }
  equal(summarize(character).stages.skin, 'done', 'fresh')
  const repicked = { ...character, stages: { ...character.stages, skeleton: { ...character.stages.skeleton, picked: 's2' } } }
  equal(summarize(repicked).stages.skin, 'stale', 'stale once skeleton is picked differently')
  assert(/flesh run was made from this run/.test(removalBlock(character, 'skeleton', 's1') ?? ''), 'a picked run a later pick was made from stays')
  equal(removalBlock(character, 'skeleton', 's2'), null, 'an unpicked run can go')
  const without = withoutRun(repicked, 'skeleton', 's2')
  equal(without.stages.skeleton.picked, 's1', 'the pick passes to the newest other finished run')
  const running = { ...character, stages: { ...character.stages, paint: { runs: [run('p1', 'paint', 'running')], picked: null } } }
  assert(/Stop this run/.test(removalBlock(running, 'paint', 'p1') ?? ''), 'a working run is stopped first')
})

test('the file route only reaches files inside a run folder', () => {
  equal(routedPath('c1', 'skin', 'r1', 'skin.glb'), 'characters/c1/skin/r1/skin.glb', 'a plain file')
  equal(routedPath('c1', 'skin', 'r1', 'live/part-3.glb'), 'characters/c1/skin/r1/live/part-3.glb', 'a live part')
  for (const [id, stage, runId, path] of [
    ['c1', 'skin', 'r1', '../r2/skin.glb'], ['c1', 'skin', 'r1', '%2e%2e/x'], ['c1', 'skin', 'r1', '..'], ['c1', 'skin', 'r1', ''],
    ['c1', 'skin', 'r1', '/etc/passwd'], ['c1', 'skin', 'r1', 'a//b'], ['c1', 'nope', 'r1', 'skin.glb'], ['../c1', 'skin', 'r1', 'skin.glb'],
    ['c1', 'skin', '..', 'skin.glb'], ['c1', 'skin', 'r1', '.hidden'], ['c1', 'skin', 'r1', 'a\\..\\b'], ['c1', 'skin', 'r1', '%zz'],
  ]) equal(routedPath(id, stage, runId, path), null, `refused: ${id} ${stage} ${runId} ${path}`)
  throws(() => runFilePath('c1', 'skin', 'r1', '../x'), /Invalid/, 'the store refuses it too')
  equal(parseRange(null, 10), 'all', 'no range')
  equal(parseRange('bytes=2-5', 10), { start: 2, end: 5 }, 'a range')
  equal(parseRange('bytes=-3', 10), { start: 7, end: 9 }, 'a suffix')
  equal(parseRange('bytes=4-', 10), { start: 4, end: 9 }, 'open ended')
  equal(parseRange('bytes=12-', 10), 'bad', 'past the end')
})

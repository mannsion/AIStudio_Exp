import { test } from 'bun:test'
import { referenceNameProblem, slotsFor, uniqueName, wordSafe } from '../../src/plugins/image-edit/domain/detail.ts'
import type { DetailReference } from '../../src/plugins/image-edit/contracts/detail.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function throws(operation: () => unknown, match: string) {
  try { operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to throw')
}

const ref = (name: string): DetailReference => ({
  id: crypto.randomUUID(), name, note: '', origin: { by: 'file', filename: `${name}.png` }, image: { width: 4, height: 3, bytes: 10 }, addedAt: 0,
})

test('{{name}} tags become <image2> … in order of first mention, a repeated name keeping its slot', () => {
  const hat = ref('hat'), car = ref('car'), logo = ref('logo')
  const { instruction, used } = slotsFor('Put {{car}} in front of the house, then {{hat}} on the man, and {{Car}} again.', [hat, car, logo])
  assert(instruction === 'Put <image2> in front of the house, then <image3> on the man, and <image2> again.', instruction)
  assert(used.map((item) => item.name).join() === 'car,hat', 'slots follow the first mention, not the shelf order')
  assert(slotsFor('Replace the logo with {{ logo }}.', [logo]).instruction === 'Replace the logo with <image2>.', 'spaces inside a tag are fine')
})

test('an instruction without tags is sent as written and uses no reference', () => {
  const { instruction, used } = slotsFor('Make it night.', [ref('hat')])
  assert(instruction === 'Make it night.' && used.length === 0)
})

test('an unknown name throws a sentence that lists the references; so does a missing shelf', () => {
  throws(() => slotsFor('Put {{cap}} on him.', [ref('hat'), ref('car')]), 'There is no reference named "cap". The references are: hat, car.')
  throws(() => slotsFor('Put {{cap}} on him.', []), 'no references yet')
})

test('a run names at most seven references', () => {
  const shelf = Array.from({ length: 8 }, (_, index) => ref(`r${index + 1}`))
  const seven = shelf.slice(0, 7).map((item) => `{{${item.name}}}`).join(' ')
  const { instruction, used } = slotsFor(`Use ${seven}.`, shelf)
  assert(used.length === 7 && instruction.endsWith('<image8>.'), instruction)
  throws(() => slotsFor(`Use ${shelf.map((item) => `{{${item.name}}}`).join(' ')}.`, shelf), 'at most 7')
})

test('names are word-safe, unique in the session and 1 to 32 characters', () => {
  const others = [{ name: 'Hat' }]
  assert(referenceNameProblem('red-hat_2', others) === null)
  assert(referenceNameProblem('hat', others)?.includes('exists'), 'unique, whatever the capitals')
  assert(referenceNameProblem('red hat', others)?.includes('not a usable name'))
  assert(referenceNameProblem('   ', others)?.includes('Give the reference a name'))
  assert(referenceNameProblem('x'.repeat(33), others)?.includes('at most 32'))
  assert(wordSafe('A red hat (final).png') === 'A-red-hat-final-png', wordSafe('A red hat (final).png'))
  assert(wordSafe('???') === 'picture' && wordSafe('x'.repeat(50)).length === 32)
  assert(uniqueName('hat', ['hat', 'Hat-2']) === 'hat-3')
  assert(uniqueName('x'.repeat(32), ['x'.repeat(32)]).length === 32 && uniqueName('x'.repeat(32), ['x'.repeat(32)]).endsWith('-2'))
})

import { test } from 'bun:test'
import { findCommand, matchingCommands } from '../../src/components/agent-chat/agent-chat.tsx'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const commands = [
  { name: 'reset', description: 'Start a new chat (images stay)', aliases: ['clear', 'new'] },
  { name: 'config', description: 'Open generation settings' },
  { name: 'research', description: 'Search the web' },
]

test('bare slash lists every command, in order', () => {
  const results = matchingCommands('/', commands)
  assert(results.length === 3)
  assert(results[0].command.name === 'reset')
})

test('a typed word matches by name or alias, prefix matches before substring matches', () => {
  const byName = matchingCommands('/conf', commands)
  assert(byName.length === 1 && byName[0].command.name === 'config')

  const byAlias = matchingCommands('/cle', commands)
  assert(byAlias.length === 1 && byAlias[0].command.name === 'reset' && byAlias[0].word === 'clear')

  // "sea" is a prefix of nothing but a substring of "research": only reachable through the substring bucket.
  const substring = matchingCommands('/sea', commands)
  assert(substring.length === 1 && substring[0].command.name === 'research')
})

test('non-slash text or text with a space matches nothing', () => {
  assert(matchingCommands('hello', commands).length === 0)
  assert(matchingCommands('/reset now', commands).length === 0)
  assert(matchingCommands('', commands).length === 0)
})

test('findCommand resolves a name or any alias, case-insensitively, exact only', () => {
  assert(findCommand(commands, 'RESET')?.name === 'reset')
  assert(findCommand(commands, 'New')?.name === 'reset')
  assert(findCommand(commands, 'cle')  === undefined)
  assert(findCommand(commands, 'conf') === undefined)
})

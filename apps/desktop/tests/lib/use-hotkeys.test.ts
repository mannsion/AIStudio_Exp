import { test } from 'bun:test'
import { matchesHotkey, parseHotkey } from '../../src/lib/hooks/use-hotkeys.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const press = (key: string, mods: Partial<{ ctrlKey: boolean; metaKey: boolean; altKey: boolean; shiftKey: boolean }> = {}) =>
  ({ key, ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, ...mods })
const is = (spec: string, event: ReturnType<typeof press>) => matchesHotkey(parseHotkey(spec), event)

test('a plain key matches only without modifiers, case-insensitively', () => {
  assert(is('ArrowLeft', press('ArrowLeft')))
  assert(is('escape', press('Escape')))
  assert(!is('ArrowLeft', press('ArrowLeft', { ctrlKey: true })))
  assert(!is('ArrowLeft', press('ArrowLeft', { shiftKey: true })))
  assert(!is('Delete', press('Backspace')))
})

test('Mod is Ctrl or Cmd, Ctrl and Meta are exact', () => {
  assert(is('Mod+Enter', press('Enter', { ctrlKey: true })))
  assert(is('Mod+Enter', press('Enter', { metaKey: true })))
  assert(!is('Mod+Enter', press('Enter')))
  assert(is('Ctrl+z', press('z', { ctrlKey: true })))
  assert(is('Ctrl+z', press('Z', { ctrlKey: true })))
  assert(!is('Ctrl+z', press('z', { metaKey: true })))
  assert(!is('Ctrl+z', press('Z', { ctrlKey: true, shiftKey: true })))
  assert(is('Ctrl+Shift+z', press('Z', { ctrlKey: true, shiftKey: true })))
  assert(!is('Alt+a', press('a')))
  assert(is('Alt+a', press('a', { altKey: true })))
})

test('Space and symbol keys', () => {
  assert(is('Space', press(' ')))
  assert(!is('Space', press(' ', { shiftKey: true })))
  assert(is('?', press('?', { shiftKey: true })))
  assert(is('Ctrl++', press('+', { ctrlKey: true, shiftKey: true })))
})

test('parseHotkey reads modifiers and the key', () => {
  const hotkey = parseHotkey('Mod+Shift+s')
  assert(hotkey.mod && hotkey.shift && !hotkey.alt && hotkey.key === 's')
  assert(parseHotkey('Esc').key === 'escape')
})

import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { cn } from '../src/lib/utils.ts'

test('cn merges conflicting Tailwind classes, last one wins', () => {
  assertEquals(cn('px-2 py-1', 'px-4'), 'py-1 px-4')
})

test('cn treats text-ui/text-small/text-micro as font sizes, not colors, so a real text color survives', () => {
  // Without registering these as a font-size group, tailwind-merge would see two
  // "text-*" color utilities and drop `text-primary-foreground`.
  assertEquals(cn('text-ui', 'text-primary-foreground'), 'text-ui text-primary-foreground')
  assertEquals(cn('text-small', 'text-micro'), 'text-micro')
})

test('cn drops falsy and undefined entries', () => {
  assertEquals(cn('a', false && 'b', undefined, null, 'c'), 'a c')
})

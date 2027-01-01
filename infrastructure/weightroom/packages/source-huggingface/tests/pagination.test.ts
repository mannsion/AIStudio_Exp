import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { parseNextLink } from '../mod.ts'

test('parseNextLink: extracts the rel="next" URL (quoted, as HF sends it)', () => {
  const header = '<https://huggingface.co/api/models?search=lora&limit=3&cursor=abc%3D>; rel="next"'
  assertEquals(parseNextLink(header), 'https://huggingface.co/api/models?search=lora&limit=3&cursor=abc%3D')
})

test('parseNextLink: unquoted rel=next also matches', () => {
  assertEquals(parseNextLink('<https://x/y?z=1>; rel=next'), 'https://x/y?z=1')
})

test('parseNextLink: a header with only rel="prev" gives null', () => {
  assertEquals(parseNextLink('<https://x/y?z=0>; rel="prev"'), null)
})

test('parseNextLink: no header at all gives null', () => {
  assertEquals(parseNextLink(null), null)
})

test('parseNextLink: picks next out of a multi-link header', () => {
  const header = '<https://x/y?p=0>; rel="prev", <https://x/y?p=2>; rel="next"'
  assertEquals(parseNextLink(header), 'https://x/y?p=2')
})

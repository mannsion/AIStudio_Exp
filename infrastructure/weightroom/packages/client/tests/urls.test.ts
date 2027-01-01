import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { createUrlHelpers } from '../src/urls.ts'
import { toSearchParams } from '../src/http.ts'

test('mediaUrl joins the base, strips a leading slash from the path', () => {
  const urls = createUrlHelpers('http://127.0.0.1:8793')
  assertEquals(urls.mediaUrl('01J/preview.webp'), 'http://127.0.0.1:8793/api/media/01J/preview.webp')
  assertEquals(urls.mediaUrl('/01J/preview.webp'), 'http://127.0.0.1:8793/api/media/01J/preview.webp')
})

test('mediaUrl works with an empty base (relative, resolved against the page — no leading slash)', () => {
  const urls = createUrlHelpers('')
  assertEquals(urls.mediaUrl('01J/preview.webp'), 'api/media/01J/preview.webp')
})

test('thumbUrl encodes the remote URL as a query parameter', () => {
  const urls = createUrlHelpers('http://127.0.0.1:8793')
  assertEquals(
    urls.thumbUrl('https://civitai.com/images/1.jpeg?width=450'),
    'http://127.0.0.1:8793/api/thumb?url=https%3A%2F%2Fcivitai.com%2Fimages%2F1.jpeg%3Fwidth%3D450',
  )
})

test('thumbUrl works with an empty base (relative, no leading slash)', () => {
  const urls = createUrlHelpers('')
  assertEquals(urls.thumbUrl('https://civitai.com/images/1.jpeg'), 'api/thumb?url=https%3A%2F%2Fcivitai.com%2Fimages%2F1.jpeg')
})

test('toSearchParams drops nullish values and repeats array keys', () => {
  const params = toSearchParams({ q: 'ink', kind: undefined, nsfw: false, state: ['running', 'queued'] })
  assertEquals(params.toString(), 'q=ink&nsfw=false&state=running&state=queued')
})

test('toSearchParams returns an empty params object for no query', () => {
  assertEquals(toSearchParams().toString(), '')
})

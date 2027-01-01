import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { imageWidth, readableMarkdown } from '../src/lib/markdown.ts'

test('readableMarkdown: a model card\'s HTML becomes markdown — links, images, headings, breaks — the rest its text', () => {
  const card = [
    '<div align="center">',
    '  <a href="https://unsloth.ai/docs"><img src="https://raw.githubusercontent.com/x/logo.png" alt="Unsloth" width="133"></a>',
    '</div>',
    '<h2>Qwen3.8-Flash-Next</h2>',
    'Read the <b>guide</b>:<br>it is short.',
    '<!-- hidden -->',
    '<ul><li>one</li><li>two</li></ul>',
  ].join('\n')
  assertEquals(
    readableMarkdown(card),
    '\n\n[![Unsloth](https://raw.githubusercontent.com/x/logo.png "width=133")](https://unsloth.ai/docs)\n\n## Qwen3.8-Flash-Next\n\nRead the **guide**:  \nit is short.\n\n- one\n- two\n\n',
  )
})

test('imageWidth: the width an HTML image asked for, read back from the title', () => {
  assertEquals(imageWidth('width=133'), 133)
  assertEquals(imageWidth('A caption'), undefined)
  assertEquals(imageWidth(undefined), undefined)
})

test('readableMarkdown: code is left exactly as written', () => {
  const card = 'Use `<start_of_turn>` here.\n\n```html\n<div>keep</div>\n```\n<span>x</span>'
  assertEquals(readableMarkdown(card), 'Use `<start_of_turn>` here.\n\n```html\n<div>keep</div>\n```\nx')
})

test('readableMarkdown: plain markdown is unchanged', () => {
  const card = '# Title\n\n- a\n- b\n\n![sample](images/a.png)\n\n| a | b |\n|---|---|\n| 1 | 2 |'
  assertEquals(readableMarkdown(card), card)
})

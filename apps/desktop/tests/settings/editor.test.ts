import { test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { addJsonProperty, emptyJsonValue, previewMarkdown, settingPresentation, settingTemplateVariables } from '../../src/components/settings-engine/editor-model.ts'
import { MarkdownSettingsPreview } from '../../src/components/settings-engine/markdown-preview.tsx'
import { CatalogProvider } from '../../src/lib/catalog/context.tsx'
import { TEST_CATALOG } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('settings editor template samples use the agent interpreter and metadata without altering the source', () => {
  const id = 'agents/profiles/image-scratchpad'
  const source = '# Sample\n\n## Instructions\nHello {{session_name}}.{{#session_description}} About {{session_description}}.{{/session_description}}{{^session_description}} No description.{{/session_description}}'
  assert(previewMarkdown(id, source, {}, false, TEST_CATALOG) === source, 'placeholder view preserves the body')
  const empty = previewMarkdown(id, source, { session_name: 'Winter' }, true, TEST_CATALOG)
  assert(empty.includes('Hello Winter. No description.') && !empty.includes('About'), 'empty sample values follow inverse-section semantics')
  const filled = previewMarkdown(id, source, { session_name: 'Winter', session_description: 'Snow scenes' }, true, TEST_CATALOG)
  assert(filled.includes('Hello Winter. About Snow scenes.') && !filled.includes('No description.'), 'set values enable conditional sections')
  assert(settingTemplateVariables(id, TEST_CATALOG).some((item) => item.name === 'session_name' && item.sections.includes('Instructions')), 'variable descriptions come from the agent catalog')
  let rejected = false
  try { previewMarkdown(id, '## Instructions\n{{not_a_value}}', {}, true, TEST_CATALOG) } catch { rejected = true }
  assert(rejected, 'preview uses the same unknown-variable validation as agent turns')
})

test('settings Markdown preview renders GFM and placeholders without executing HTML or loading images', () => {
  const html = renderToStaticMarkup(createElement(CatalogProvider, { catalog: TEST_CATALOG, children: createElement(MarkdownSettingsPreview, {
    id: 'agents/toolsets/research',
    value: '# Preview\n\n| A | B |\n| --- | --- |\n| one | two |\n\n{{name}} {{#enabled}}\n\n<script>alert(1)</script>\n\n[unsafe](javascript:alert%281%29)\n\n![remote](https://example.invalid/track.png)',
  }) }))
  assert(html.includes('<table>') && html.includes('<th>A</th>'), 'GFM tables render structurally')
  assert(html.includes('<code>{{name}}</code>') && html.includes('<code>{{#enabled}}</code>'), 'template placeholders remain explicit safe text')
  assert(!html.includes('<script') && !html.includes('href="javascript:'), 'HTML and unsafe links cannot execute')
  assert(!html.includes('<img') && !html.includes('src="https://example.invalid'), 'preview does not fetch embedded image URLs')
})

test('structured settings editing keeps special property names as data and supports JSON value types', () => {
  const value = addJsonProperty({ existing: true }, '__proto__', 'object')
  assert(Object.getPrototypeOf(value) === Object.prototype && Object.hasOwn(value, '__proto__'), 'special names cannot alter object inheritance')
  assert(JSON.stringify(value) === '{"existing":true,"__proto__":{}}')
  assert(emptyJsonValue('boolean') === false && emptyJsonValue('number') === 0 && emptyJsonValue('null') === null)
  assert(Array.isArray(emptyJsonValue('array')) && emptyJsonValue('string') === '')
  let rejected = false
  try { addJsonProperty(value, 'existing', 'string') } catch { rejected = true }
  assert(rejected, 'adding a property cannot overwrite an existing value')
  assert(settingPresentation({ id: 'workspace/settings', kind: 'json', value: {} }, TEST_CATALOG).group === 'Workspace defaults')
  assert(settingPresentation({ id: 'agents/toolsets/research', kind: 'markdown', value: '# My research\n' }, TEST_CATALOG).title === 'My research')
})

import { tmpdir } from 'node:os'
import { readFileSync } from 'node:fs'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { agentDocSpec as agentDocSpecWith, requiredAgentDocIds, validateAgentDoc as validateAgentDocWith } from '../../src/lib/agent-docs/catalog.ts'
import { createAgentDocs as createAgentDocsWith } from '../../src/lib/agent-docs/docs.ts'
import { checkTemplate, fieldItems, findSection, joinAgentDoc, listItems, parseAgentDoc, renderTemplate, splitAgentDoc, tagItems } from '../../src/lib/agent-docs/format.ts'
import { defaultAgentDocsDirectory } from '../../src/server/agent-docs/defaults.ts'
import { createAgentDocStore } from '../../src/server/agent-docs/store.ts'
import { createDiskFileStore, type FileStore } from '../../src/server/storage/file-store.ts'
import { decodeSettingsDocument, settingsDocumentPath } from '../../src/lib/settings-engine/documents.ts'
import { createSettingsEngine } from '../../src/server/settings-engine/engine.ts'
import { defaultSettingsDirectory, readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'
import { validateSetting, validateSettingsSet } from '../../src/server/settings-engine/validate.ts'
import { withSettingsFixture, TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { testDocs } from '../support/agent-docs.ts'

const agentDocSpec = (id: string) => agentDocSpecWith(id, TEST_CATALOG)
const validateAgentDoc = (id: string, text: string) => validateAgentDocWith(id, text, TEST_CATALOG)
const createAgentDocs = (texts: Readonly<Record<string, string>>, defaults: Readonly<Record<string, string>> = {}) => createAgentDocsWith(texts, TEST_CATALOG, TEST_POLICIES, defaults)

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function rejects(operation: () => Promise<unknown>, match: string) {
  try { await operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to throw')
}

test('docs are Markdown: a title, a description and ## sections; comments never reach the text', () => {
  const doc = parseAgentDoc('# Ink\nIntro line.\n\n## Rules\n<!-- a note -->\n- one\n  continued\n- two\n\n## Sampling\n- cfg: 5\n- sampler: euler\n\n## Tags\nmasterpiece, best quality\n```\n## not a heading\n```\n')
  assert(doc.title === 'Ink' && doc.intro === 'Intro line.' && doc.sections.map((section) => section.name).join() === 'Rules,Sampling,Tags')
  assert(listItems(findSection(doc, 'rules')!.text).join('|') === 'one continued|two', 'sections are found case-insensitively; indented lines continue a bullet')
  assert(JSON.stringify(fieldItems(findSection(doc, 'Sampling')!.text)) === '[["cfg","5"],["sampler","euler"]]')
  assert(tagItems(findSection(doc, 'Tags')!.text).slice(0, 2).join('|') === 'masterpiece|best quality' && findSection(doc, 'Tags')!.text.includes('## not a heading'), 'fenced code keeps its headings')
})

test('templates: values, sections that need a value or its absence, and errors for unknown names', () => {
  const template = 'Hi {{name}}.{{#tags}} Tags: {{tags}}.{{/tags}}{{^tags}} No tags.{{/tags}}\n\n\n\nEnd.'
  assert(renderTemplate(template, { name: 'Ann', tags: ['a', 'b'] }) === 'Hi Ann. Tags: a, b.\n\nEnd.')
  assert(renderTemplate(template, { name: 'Ann', tags: [] }) === 'Hi Ann. No tags.\n\nEnd.')
  assert(renderTemplate('{{text}}', { text: 'keep\n\n\n\nthis' }) === 'keep\n\n\n\nthis', 'values are put in as they are')
  assert(renderTemplate('{{#a}}A{{#b}}B{{/b}}{{/a}}', { a: true, b: 0 }) === 'A', 'nested sections; zero is unset')
  assert(checkTemplate('{{#a}}x', ['a']).some((problem) => problem.includes('never closed')))
  assert(checkTemplate('{{nope}}', ['a']).some((problem) => problem.includes('not a value')))
  assert(checkTemplate('{{a', ['a']).some((problem) => problem.includes('not a complete')))
  let threw = false
  try { renderTemplate('{{missing}}', {}) } catch { threw = true }
  assert(threw, 'rendering refuses names it has no value for')
})

test('every default doc is valid and every template renders with the values the app offers', () => {
  for (const id of testDocs.ids) {
    const spec = agentDocSpec(id)
    assert(spec, `${id} is a doc the app reads`)
    const problems = validateAgentDoc(id, readFileSync(join(defaultAgentDocsDirectory(), `${id}.md`), 'utf8'))
    assert(!problems.length, `${id}: ${problems.join(' ')}`)
    for (const section of spec.sections.filter((item) => item.kind === 'template')) {
      const values = Object.fromEntries(Object.keys(section.values ?? {}).map((name) => [name, 'x']))
      assert(typeof testDocs.render(id, section.name, values) === 'string')
    }
  }
  for (const id of ['session', 'engines/guide', 'engines/sdxl', 'engines/sdxl/illustrious', 'profiles/image-scratchpad', 'toolsets/image-session']) assert(testDocs.ids.includes(id), id)
})

test('validation names what is wrong: unknown or repeated sections, missing ones, unknown values, bad sizes and styles', () => {
  const problems = (id: string, text: string) => validateAgentDoc(id, text).join('\n')
  assert(problems('toolsets/research', '## Instructions\nUse it.\n\n## Tool: ask_research\nAsk.\n\n## Extra\nx') .includes('## Extra is not a section'))
  assert(problems('toolsets/research', '## Instructions\nUse {{nope}}.\n\n## Tool: ask_research\nAsk.').includes('{{nope}} is not a value'))
  assert(problems('toolsets/research', '## Instructions\nUse it.') === '', 'a section left out reads from the default')
  assert(problems('toolsets/research', '## Instructions\nUse it.\n\n## Tool: ask_research\n').includes('is empty'))
  assert(problems('toolsets/research', '## Instructions\na\n\n## instructions\nb\n\n## Tool: ask_research\nAsk.').includes('appears twice'))
  // Sizes is retired (sizes now come from Weightroom per model): a doc that kept it from before stays valid, unchecked.
  assert(problems('engines/sdxl', '## Description\nd\n\n## Sizes\n- 2:3 portrait: 832 by 1216\n\n## Edit usage\nu') === '', 'a retired section never produces a problem')
  assert(problems('engines/sdxl/illustrious', '## Style\nwords').includes('Style is one of: tags, phrases, prose'))
  assert(problems('engines/sdxl/illustrious', '## Negative tags\n{{inherited}}, x').includes('needs ## Extends'))
  assert(problems('nothing/here', '').includes('not an agent doc'))
})

test('agent docs use encrypted settings inheritance; saves validate the whole set and revert restores global defaults', async () => {
  await withSettingsFixture(async ({ engine }) => {
    const store = createAgentDocStore(engine)
    const global = createAgentDocStore(engine, 'global')
    const listed = await store.list()
    assert(listed.some((doc) => doc.id === 'toolsets/research' && doc.group === 'Tools' && !doc.overridden && doc.title === 'Research tool'))
    const original = String((await engine.read('global', 'agents/toolsets/research')).value)
    const own = original.replace('Research: for questions', 'Research (workspace copy): for questions')
    const saved = await store.save('toolsets/research', own)
    assert(saved.overrideText === own && (await store.list()).find((doc) => doc.id === 'toolsets/research')?.overridden)
    assert((await store.load()).render('toolsets/research', 'Instructions', {}).startsWith('Research (workspace copy)'), 'turns read the workspace copy')

    await rejects(() => store.save('toolsets/research', '## Instructions\n{{oops}}'), 'not a value')
    const broken = String((await engine.read('global', 'agents/engines/sdxl/noobai')).value).replace('## Extends\nillustrious', '## Extends\nmissing-one')
    await rejects(() => store.save('engines/sdxl/noobai', broken), 'extends "missing-one"')
    await rejects(() => store.save('toolsets/nope', ''), 'Unknown settings document')

    const nextGlobal = original.replace('Research: for questions', 'Shared research: for questions')
    await global.save('toolsets/research', nextGlobal)
    assert((await store.load()).render('toolsets/research', 'Instructions', {}).startsWith('Research (workspace copy)'), 'an inherited change does not silently discard a conflicting workspace override')
    const reverted = await store.revert('toolsets/research')
    assert(reverted.overrideText === null && (await store.load()).render('toolsets/research', 'Instructions', {}).startsWith('Shared research:'), 'revert uses the encrypted global setting rather than reading disk')
    assert(reverted.file === 'defaultSettings/agents/toolsets/research.md')
  })
})

test('agent document catalog accepts registered documents and rejects inherited object keys', () => {
  for (const id of [...testDocs.ids, 'engines/sdxl/custom-preset']) {
    assert(agentDocSpec(id) !== null, id)
    assert(settingsDocumentPath(`agents/${id}`, 'markdown') === `agents/${id}.md`)
  }
  for (const id of ['toolsets/constructor', 'profiles/constructor', 'toolsets/__proto__', 'profiles/__proto__', 'toolsets/toString', 'unknown', 'engines/sdxl/pony/extra']) assert(agentDocSpec(id) === null, id)
})

test('agent doc save and revert capture their workspace while settings snapshots stay ordered', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-agent-doc-queue-'))
  try {
    const first = createDiskFileStore(join(root, 'first'))
    const second = createDiskFileStore(join(root, 'second'))
    const global = createDiskFileStore(join(root, 'global'))
    let active: FileStore | null = first
    const engine = createSettingsEngine({
      global: async () => global,
      workspace: () => active,
      defaults: () => readDefaultSettings(defaultSettingsDirectory()),
      validate: validateSetting,
      validateSet: validateSettingsSet,
    })
    await engine.initialize()
    const store = createAgentDocStore(engine)
    const path = settingsDocumentPath('agents/toolsets/research', 'markdown')
    const text = '# Research\n\n## Instructions\nUse this workspace copy.'
    const other = '# Research\n\n## Instructions\nUse the other workspace.'
    active = second
    await store.save('toolsets/research', other)

    active = first
    const saving = store.save('toolsets/research', text)
    const savedSnapshot = engine.export('workspace')
    active = second
    const [saved, snapshot] = await Promise.all([saving, savedSnapshot])
    assert(saved.overrideText?.includes('Use this workspace copy.'), 'the save response reads the originally captured workspace')
    assert(String(decodeSettingsDocument(path, snapshot[path]).value).includes('Use this workspace copy.'), 'a queued snapshot sees the completed save')
    assert((await store.detail('toolsets/research')).overrideText?.includes('Use the other workspace.'), 'a switch cannot redirect the save')

    active = first
    const reverting = store.revert('toolsets/research')
    const revertedSnapshot = engine.export('workspace')
    active = second
    const [reverted, reset] = await Promise.all([reverting, revertedSnapshot])
    assert(reverted.overrideText === null && String(decodeSettingsDocument(path, reset[path]).value).includes('Research: for questions'), 'the reset response and following snapshot use the original workspace')
    assert((await store.detail('toolsets/research')).overrideText?.includes('Use the other workspace.'), 'a switch cannot redirect the revert')

    active = null
    await rejects(() => store.load(), 'Open a workspace')
    await rejects(() => store.save('toolsets/research', text), 'Open a workspace')
  } finally {
    await rm(root, { recursive: true, force: true })
  }
})

test('concurrent agent doc saves validate against earlier queued edits before writing', async () => {
  await withSettingsFixture(async ({ engine }) => {
    const store = createAgentDocStore(engine)
    const first = store.save('engines/sdxl/illustrious', '## Extends\npony')
    const second = store.save('engines/sdxl/pony', '## Extends\nillustrious')
    const results = await Promise.allSettled([first, second])
    assert(results[0].status === 'fulfilled', 'the first queued preset change is valid')
    assert(results[1].status === 'rejected' && String(results[1].reason).includes('loop'), 'the second change is rejected because together they would cycle')
    assert((await engine.read('workspace', 'agents/engines/sdxl/pony')).inherited, 'a rejected change writes no override')
    assert((await store.load()).prompting.sdxl.presets.length > 0, 'the persisted set remains usable')
  })
})

test('the set builds the engines\' prompting; a broken preset chain is refused', () => {
  const texts = Object.fromEntries(testDocs.ids.map((id) => [id, readFileSync(join(defaultAgentDocsDirectory(), `${id}.md`), 'utf8')]))
  assert(createAgentDocs(texts).prompting.sdxl.presets.map((preset) => preset.id).join() === 'sdxl,bigasp,illustrious,noobai,pony', createAgentDocs(texts).prompting.sdxl.presets.map((preset) => preset.id).join())
  let threw = ''
  try { createAgentDocs({ ...texts, 'engines/sdxl/pony': texts['engines/sdxl/pony'].replace('## Extends\nsdxl', '## Extends\npony') }) } catch (error) { threw = String(error) }
  assert(threw.includes('loop'), threw)
})

test('a phrases preset gets the engine\'s phrase rules, not its tag rules, and joins like tags', async () => {
  const { composePrompt } = await import('../../src/lib/image-inference/prompt.ts')
  const texts = Object.fromEntries(testDocs.ids.map((id) => [id, readFileSync(join(defaultAgentDocsDirectory(), `${id}.md`), 'utf8')]))
  const phrased = texts['engines/sdxl/sdxl'].replace('## Style\ntags', '## Style\nphrases')
  assert(!validateAgentDoc('engines/sdxl/sdxl', phrased).length)
  const own = createAgentDocs({ ...texts, 'engines/sdxl/sdxl': phrased }).prompting.sdxl.presets[0]
  assert(own.style === 'phrases' && own.rules.some((rule) => rule.startsWith('(phrase:1.2)')) && !own.rules.some((rule) => /adult age tag|comma-separated tags/.test(rule)), own.rules.join(' | '))
  assert(own.rules.at(-1)?.startsWith('Text in the image'), 'the rules for every preset come last')
  assert(composePrompt(own, { prompt: 'a red fox, sitting in snow, a red fox' }, { guidance: true }).prompt === 'a red fox, sitting in snow')
})

test('a workspace copy saved before a section existed reads that section from the default', () => {
  const texts = Object.fromEntries(testDocs.ids.map((id) => [id, readFileSync(join(defaultAgentDocsDirectory(), `${id}.md`), 'utf8')]))
  const old = '# Image session tools\n\n## Instructions\nMy own rules.\n\n## Tool: generate\nMine.'
  const docs = createAgentDocs({ ...texts, 'toolsets/image-session': old }, texts)
  assert(docs.text('toolsets/image-session', 'Instructions') === 'My own rules.' && docs.text('toolsets/image-session', 'Tool: generate') === 'Mine.', 'its own sections win')
  assert(docs.text('toolsets/image-session', 'Tool: loop').startsWith('Starts a loop') && docs.text('toolsets/image-session', 'Rate').includes('art director'), 'missing ones come from the default')
})

test('the guided editor splits every shipped agent document without loss and its edits stay valid', () => {
  for (const id of testDocs.ids) {
    const text = readFileSync(join(defaultAgentDocsDirectory(), `${id}.md`), 'utf8')
    const parts = splitAgentDoc(text)
    assert(joinAgentDoc(parts) === text.replace(/\n{3,}/g, '\n\n'), `${id} round-trips (blank-line runs become one)`)
    assert(agentDocSpec(id), `${id} has a contract in code`)
    const spec = agentDocSpec(id)!
    assert(parts.sections.every((section) => spec.sections.some((item) => item.name.toLowerCase() === section.name.toLowerCase())), `${id}: every shipped section is in its contract`)
    // a list edit as the editor makes it (one bullet per row), and removing an optional section, keep it valid
    const edited = parts.sections.map((section) => spec.sections.find((item) => item.name.toLowerCase() === section.name.toLowerCase())?.kind === 'list' && /^[-*]\s/m.test(section.body)
      ? { ...section, body: `${section.body}\n- One more rule.` } : section)
      .filter((section) => spec.sections.find((item) => item.name.toLowerCase() === section.name.toLowerCase())?.required === true)
    const problems = validateAgentDoc(id, joinAgentDoc({ ...parts, sections: edited }))
    assert(!problems.length, `${id}: ${problems.join(' | ')}`)
  }
})

test('agent document contracts live in code: engines and their presets from the catalog, unknown ids have none', () => {
  const engine = engineRegistry(TEST_CATALOG).image[0]!.id
  assert(agentDocSpec(`engines/${engine}`)?.group === 'Engines')
  assert(agentDocSpec(`engines/${engine}/my-style`)?.group === 'Presets')
  assert(agentDocSpec('engines/not-an-engine') === null && agentDocSpec(`engines/${engine}/Bad Name`) === null && agentDocSpec('profiles/nobody') === null)
})

test('a section with fixed choices accepts only them (a preset style)', () => {
  const engine = engineRegistry(TEST_CATALOG).image[0]!.id
  const style = agentDocSpec(`engines/${engine}/mine`)!.sections.find((section) => section.name === 'Style')
  assert(style?.choices?.join() === 'tags,phrases,prose', String(style?.choices))
  assert(!validateAgentDoc(`engines/${engine}/mine`, '# Mine\n\n## Style\nphrases\n').length)
  for (const text of ['haiku', '']) assert(validateAgentDoc(`engines/${engine}/mine`, `# Mine\n\n## Style\n${text}\n`).some((problem) => problem === '## Style is one of: tags, phrases, prose (or leave the section out).'), `"${text}" is refused`)
  assert(!validateAgentDoc(`engines/${engine}/mine`, '# Mine\n\n## Families\nsdxl\n').length, 'left out: inherited')
})

test('each new image engine has the agent doc its catalog requires, with its own preset, and both pass their specs', async () => {
  const required = requiredAgentDocIds(TEST_CATALOG)
  const directory = defaultAgentDocsDirectory()
  for (const engine of ['flux3-klein', 'moss-image', 'anima', 'z-image', 'ponyv7', 'chroma', 'hidream-o1', 'ideogram4', 'minimax-h3-image', 'ideogram46', 'ming-image', 'sensenova-u16']) {
    assert(required.includes(`engines/${engine}`), `${engine}: its engine doc is required by the catalog`)
    for (const id of [`engines/${engine}`, `engines/${engine}/${engine}`]) {
      assert(testDocs.ids.includes(id), `${id} ships`)
      const problems = validateAgentDoc(id, await readFile(join(directory, `${id}.md`), 'utf8'))
      assert(!problems.length, `${id}: ${problems.join(' ')}`)
    }
  }
})

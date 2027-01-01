import { readFile } from 'node:fs/promises'
import { test } from 'bun:test'
import catalog from '../../defaultSettings/app/catalog.json' with { type: 'json' }
import { parseAgentDoc } from '../../src/lib/agent-docs/format.ts'
import { scriptsAgentDocs, SCRIPTS_PROFILE_VALUES } from '../../src/plugins/video/scripts/contracts/agent-docs.ts'
import { SCRIPTS_AGENT, SCRIPTS_SUBJECT, SCRIPTS_TOOLS, SCRIPTS_TOOLSETS } from '../../src/plugins/video/scripts/contracts/targets.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const docsDirectory = new URL('../../defaultSettings/agents/', import.meta.url)
const read = (path: string) => readFile(new URL(path, docsDirectory), 'utf8')

test('every Scripts toolset doc has Instructions and one Tool section per tool, each ending in an Example', async () => {
  for (const id of SCRIPTS_TOOLSETS) {
    const doc = parseAgentDoc(await read(`toolsets/${id}.md`))
    const names = doc.sections.map((section) => section.name)
    // the make toolset also holds the words of its one-off tags request (asked before a tag-prompted drawing), after its tools
    const extra = id === 'video-scripts-make' ? ['Tags request'] : []
    const expected = ['Instructions', ...SCRIPTS_TOOLS[id].map((name) => `Tool: ${name}`), ...extra]
    assert(names.join('|') === expected.join('|'), `${id}: sections ${names.join(', ')}`)
    for (const section of doc.sections.filter((one) => one.name.startsWith('Tool: '))) {
      const last = section.text.trim().split('\n').pop() ?? ''
      assert(/Example: `[a-z_]+\(.*\)`$/.test(last), `${id} ${section.name} ends in an Example line`)
    }
    assert(scriptsAgentDocs[`toolsets/${id}`]?.sections.length === expected.length, `${id} contract has the same sections`)
  }
})

test('the profile doc has the contract\'s sections and uses only its values', async () => {
  const text = await read(`profiles/${SCRIPTS_AGENT}.md`)
  const doc = parseAgentDoc(text)
  const contract = scriptsAgentDocs[`profiles/${SCRIPTS_AGENT}`].sections.map((section) => section.name)
  assert(doc.sections.map((section) => section.name).join('|') === contract.join('|'), 'profile sections match the contract')
  for (const [, name] of text.matchAll(/\{\{[#^/]?([a-z_]+)\}\}/g)) assert(name in SCRIPTS_PROFILE_VALUES, `unknown value ${name}`)
})

test('the catalog\'s Scripts toolsets carry exactly the tools of SCRIPTS_TOOLS and the profile requires them all', () => {
  for (const id of SCRIPTS_TOOLSETS) {
    const toolset = catalog.value.toolsets.find((item) => item.id === id)
    assert(toolset, `${id} is in the catalog`)
    assert(toolset.subjects.join() === SCRIPTS_SUBJECT, `${id} serves the Scripts session`)
    assert(Object.keys(toolset.tools).sort().join() === [...SCRIPTS_TOOLS[id]].sort().join(), `${id} tools match`)
  }
  const profile = catalog.value.agentProfiles.find((item) => item.id === SCRIPTS_AGENT)
  assert(profile && profile.subject === SCRIPTS_SUBJECT, 'the profile is in the catalog')
  assert([...profile.required].sort().join() === [...SCRIPTS_TOOLSETS].sort().join(), 'the profile requires every toolset')
})

test('set_flow and set_engines, the flow and engines values are in the contract, the toolsets and the docs', async () => {
  assert(SCRIPTS_TOOLS['video-scripts-core'].includes('set_flow') && SCRIPTS_TOOLS['video-scripts-make'].includes('set_engines'), 'the tools are in their toolsets')
  assert('flow' in SCRIPTS_PROFILE_VALUES && 'engines' in SCRIPTS_PROFILE_VALUES, 'the profile values are registered')
  const core = scriptsAgentDocs['toolsets/video-scripts-core'].sections.map((section) => section.name)
  const make = scriptsAgentDocs['toolsets/video-scripts-make'].sections.map((section) => section.name)
  assert(core.includes('Tool: set_flow') && make.includes('Tool: set_engines'), 'the contract has their sections')
  assert((await read('toolsets/video-scripts-make.md')).includes('set_engines(job="bare", engine="krea2"'), 'set_engines is shown with its example')
})

test('look, judge and the unchecked value are in the tools, the contract and the docs', async () => {
  assert(SCRIPTS_TOOLS['video-scripts-core'].includes('look') && SCRIPTS_TOOLS['video-scripts-make'].includes('judge'), 'the tools are in their toolsets')
  assert('unchecked' in SCRIPTS_PROFILE_VALUES, 'the profile value is registered')
  const core = scriptsAgentDocs['toolsets/video-scripts-core'].sections.map((section) => section.name)
  const make = scriptsAgentDocs['toolsets/video-scripts-make'].sections.map((section) => section.name)
  assert(core.includes('Tool: look') && make.includes('Tool: judge'), 'the contract has their sections')
  const story = scriptsAgentDocs['toolsets/video-scripts-story'].sections.map((section) => section.help).join(' ')
  assert(/sound/.test(story), 'the story tools mention the soundscape')
  assert((await read('toolsets/video-scripts-core.md')).includes('## Tool: look') && (await read('toolsets/video-scripts-make.md')).includes('## Tool: judge'), 'the seed docs describe them')
})

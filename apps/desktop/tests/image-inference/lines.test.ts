import { test } from 'bun:test'
import { engineLines, findLine, lineDefaultModel, lineModels, lineOfModel, linePath, lineTitle, parseLineId } from '../../src/lib/image-inference/lines.ts'
import type { ImageModelCatalog, ImageModelOption } from '../../src/lib/image-inference/catalog.ts'
import { testDocs } from '../support/agent-docs.ts'

/** Engine lines: what a scratchpad session is pinned to, read from the shipped presets (their short names and `Extends`). */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const lines = engineLines(testDocs.prompting)
const option = (name: string, lineage: string[]): ImageModelOption => ({ id: `rec-${name}`, name, title: name, family: lineage[0] ?? null, familyLabel: null, lineage, triggerWords: [], nsfw: false })
const catalog = (models: ImageModelOption[], defaultModel: string | null = null): ImageModelCatalog => ({ engine: 'sdxl', models, loras: [], vaes: [], standardVae: null, defaultModel, standardModel: null, error: null })

test('every engine is a line; its family presets nest under the preset they extend', () => {
  const byId = new Map(lines.map((line) => [line.id, line]))
  assert(byId.get('sdxl:sdxl')?.depth === 0 && byId.get('sdxl:sdxl')?.parent === null && byId.get('sdxl:sdxl')?.short === 'SDXL')
  assert(byId.get('sdxl:illustrious')?.parent === 'sdxl:sdxl' && byId.get('sdxl:illustrious')?.short === 'Illustrious')
  assert(byId.get('sdxl:noobai')?.parent === 'sdxl:illustrious' && byId.get('sdxl:noobai')?.depth === 2, JSON.stringify(byId.get('sdxl:noobai')))
  assert(byId.get('sdxl:pony')?.parent === 'sdxl:sdxl')
  assert(byId.get('qwen-image:qwen-image')?.short === 'Qwen 2.1' && byId.get('qwen-image:qwen-image')?.style === 'prose')
  // an engine's own line comes first, its lines after it, parents before children
  const order = lines.filter((line) => line.engine === 'sdxl').map((line) => line.preset)
  assert(order[0] === 'sdxl' && order.indexOf('illustrious') < order.indexOf('noobai'), order.join(', '))
  assert(lines.every((line) => line.description.length > 0), 'every line says what it is for')
})

test('a line is found by its id, short name, title, preset or engine; its title runs from the engine down', () => {
  assert(findLine(lines, 'Qwen 2.1')?.id === 'qwen-image:qwen-image')
  assert(findLine(lines, 'illustrious')?.id === 'sdxl:illustrious')
  assert(findLine(lines, 'SDXL')?.id === 'sdxl:sdxl')
  assert(findLine(lines, 'qwen-image')?.id === 'qwen-image:qwen-image')
  assert(findLine(lines, 'sdxl:pony')?.id === 'sdxl:pony')
  assert(findLine(lines, 'nothing like it') === null)
  assert(lineTitle(lines, 'sdxl:noobai') === 'SDXL › Illustrious › NoobAI')
  assert(linePath(lines, 'sdxl:pony').map((line) => line.short).join('/') === 'SDXL/Pony')
  assert(parseLineId('sdxl:illustrious')?.preset === 'illustrious' && parseLineId('sdxl') === null)
})

test('a line holds only the models whose family selects its preset, and its default model is one of them', () => {
  const illustrious = option('sdxl/nova.safetensors', ['illustrious', 'sdxl'])
  const noob = option('sdxl/noob.safetensors', ['noobai', 'illustrious', 'sdxl'])
  const pony = option('sdxl/pony.safetensors', ['pony', 'sdxl'])
  const plain = option('sdxl/base.safetensors', ['sdxl'])
  const all = catalog([pony, noob, illustrious, plain], 'sdxl/pony.safetensors')
  const line = (id: string) => lines.find((item) => item.id === id)!
  assert(lineModels(testDocs.prompting, line('sdxl:illustrious'), all).map((item) => item.name).join() === illustrious.name, 'NoobAI checkpoints are their own line')
  assert(lineModels(testDocs.prompting, line('sdxl:sdxl'), all).map((item) => item.name).join() === plain.name)
  assert(lineOfModel(testDocs.prompting, 'sdxl', noob.lineage) === 'sdxl:noobai')
  // the engine's default is used when it is on the line, else the line's first installed model, else none
  assert(lineDefaultModel(testDocs.prompting, line('sdxl:pony'), all) === pony.name)
  assert(lineDefaultModel(testDocs.prompting, line('sdxl:illustrious'), all) === illustrious.name)
  assert(lineDefaultModel(testDocs.prompting, line('sdxl:illustrious'), catalog([pony])) === null)
})

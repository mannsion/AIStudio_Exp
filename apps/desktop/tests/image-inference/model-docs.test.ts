import { test } from 'bun:test'
import { cardText, companionLoras, modelDocs, pageExamples } from '../../src/server/image-inference/model-docs.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const CARD = `<p>Makes <b>ink</b> drawings. See <a href="https://example.com">my page</a>.</p>
![preview](https://example.com/a.png)

V2: retrained
v1.5 first try

## Tips
- Use **ink sketch** at 0.8 strength
- Put \\[color\\] lineart in the negative &amp; keep it short
`

const record = (extra: Record<string, unknown> = {}) => ({ name: 'Ink', version: 'v2', url: 'https://civitai.com/models/1', creator: { name: 'someone' }, baseModel: 'Illustrious', overrides: {}, classification: { family: 'illustrious' }, triggerWords: ['ink sketch'], tags: ['style'], description: '<p>From the description.</p>', media: [], ...extra })

test('a model page is its whole text as plain text: nothing cut, no markup, links or images', () => {
  const text = cardText('<p>One&nbsp;<i>two</i></p><br>[three](https://x.y) ![img](https://x.y/i.png) https://x.y/z')
  assert(text === 'One two\n\nthree', JSON.stringify(text))
  const docs = modelDocs({ record: record(), media: [] } as never, CARD + '\n' + 'x'.repeat(20000))
  assert(docs.text.startsWith('Makes ink drawings. See my page.') && docs.text.includes('V2: retrained') && docs.text.includes('Use ink sketch at 0.8 strength'), 'every line stays, the version notes too')
  assert(docs.text.length > 20000, 'a long page is never cut')
  assert(docs.title === 'Ink · v2' && docs.baseModel === 'Illustrious' && docs.triggerWords.join() === 'ink sketch' && docs.tags.join() === 'style' && docs.creator === 'someone')
  assert(modelDocs({ record: record(), media: [] } as never, null).text === 'From the description.', 'without a card, the description')
  assert(modelDocs({ record: record({ description: undefined }), media: [] } as never, null).text === '', 'an empty page is empty, not invented')
})

test('every distinct example prompt is kept, in order, with its negative, settings and the LoRAs it used', () => {
  const media = (meta?: Record<string, unknown>) => ({ url: 'u', role: 'gallery' as const, kind: 'image' as const, nsfwLevel: 1, width: 832, height: 1216, ...(meta ? { meta } : {}) })
  const examples = pageExamples([media(), media({ prompt: '1girl, ink sketch', negativePrompt: 'lowres', steps: 20, cfgScale: 5, resources: [{ type: 'lora', name: 'line-art', weight: 0.8 }] }), media({ prompt: '1girl, ink sketch' }), media({ prompt: '1boy <lora:shade:0.5>' }), media({ prompt: 'third' })])
  assert(examples.length === 3 && examples.map((item) => item.prompt).join('|') === '1girl, ink sketch|1boy <lora:shade:0.5>|third', JSON.stringify(examples))
  assert(examples[0].negative === 'lowres' && examples[0].settings === 'steps 20 · cfg 5' && examples[0].loras?.join() === 'line-art@0.8')
  assert(examples[1].loras?.join() === 'shade@0.5' && examples[2].loras === undefined)
})

test('companion LoRAs are read from resources/civitaiResources, Lora hashes and <lora:name:weight> tags, most used first with their median weight', () => {
  const media = (meta: Record<string, unknown>) => ({ url: 'u', role: 'gallery' as const, kind: 'image' as const, nsfwLevel: 1, meta })
  const view = {
    record: { description: '' },
    media: [
      media({ prompt: '1girl <lora:line-art:0.8> ink', resources: [{ type: 'lora', name: 'line-art', weight: 0.8 }] }),
      media({ prompt: '1girl', civitaiResources: [{ type: 'LORA', modelName: 'line-art', weight: 0.6 }] }),
      media({ prompt: '1girl', 'Lora hashes': 'line-art: abc123, shading: def456' }),
      media({ prompt: '1boy <lora:shading:0.5>' }),
      media({}),
    ],
  }
  const docs = modelDocs({ ...view, record: record() } as never, null)
  assert(docs.loraSample === 5, 'every example image with generation data counts toward the sample')
  assert(docs.loras[0].name === 'line-art' && docs.loras[0].count === 3 && docs.loras[0].weight === 0.7, JSON.stringify(docs.loras))
  assert(docs.loras[1].name === 'shading' && docs.loras[1].count === 2 && docs.loras[1].weight === 0.5)

  const companions = companionLoras(docs, [{ id: 'id-line-art', name: 'line-art', title: 'Line Art' } as never])
  assert(companions[0].name === 'line-art' && companions[0].of === 5 && companions[0].installed === 'line-art')
  assert(companions[1].name === 'shading' && companions[1].installed === null, 'a companion nothing installed matches stays unmatched')
})

test('the stored page\'s gallery adds every kept example beyond the downloaded images, each counted once', () => {
  const shown = { url: 'api/media/r/0.png', role: 'preview' as const, kind: 'image' as const, nsfwLevel: 1, meta: { prompt: 'ink heron' } }
  const page = {
    gallery: [
      { url: 'https://image.civitai.com/a.png', nsfwLevel: 1, kind: 'image' as const, meta: { prompt: 'ink heron' } },
      { url: 'https://image.civitai.com/b.png', nsfwLevel: 1, kind: 'image' as const, meta: { prompt: 'ink crane <lora:wash:0.6>', negativePrompt: 'color', steps: 24 } },
      { url: 'https://image.civitai.com/c.png', nsfwLevel: 1, kind: 'image' as const },
    ],
  }
  const view = { record: record({ media: [{ sourceUrl: 'https://image.civitai.com/a.png' }] }), media: [shown] }
  const docs = modelDocs(view as never, null, page)
  assert(docs.examples.map((example) => example.prompt).join('|') === 'ink heron|ink crane <lora:wash:0.6>', JSON.stringify(docs.examples))
  assert(docs.examples[1].negative === 'color' && docs.examples[1].settings === 'steps 24' && docs.examples[1].loras?.[0] === 'wash@0.6')
  assert(docs.loraSample === 2, 'the downloaded image and its gallery twin are one example; an image without generation data names nothing')
})

test('a model\'s docs carry the notes the model assistant wrote, empty without any', () => {
  const notes = [{ topic: 'ink style', verdict: 'recommended', text: 'Clean lines.', prompting: 'ink sketch', strength: 0.8, author: 'AIStudio model scout' }]
  assert(modelDocs({ record: record(), media: [] } as never, null, null, new Map(), { notes }).notes[0].topic === 'ink style')
  assert(modelDocs({ record: record(), media: [] } as never, null).notes.length === 0)
})

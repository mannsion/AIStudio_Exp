import { test } from 'bun:test'
import assert from 'node:assert/strict'
import { composeLayout, gridBox, layoutIds, layoutProblem, layoutTokens, type LayoutElement } from '../../src/lib/image-inference/layout.ts'

const SQUARE = { width: 1024, height: 1024 }

test('flux3: BFL\'s documented example composes byte for byte', () => {
  const background = 'A flat field of neon yellow-green with a subtle paper texture and fine, organic grain.'
  const silhouette = 'A black silhouette of a person in motion, made of dense stippled ink. The leading edges are solid; the trailing arm and leg dissolve into coarse square pixels and scattered dots.'
  const elements: LayoutElement[] = [
    { noun: 'background', box: [0, 0, 1000, 1000], desc: background },
    { noun: 'silhouette', box: [150, 150, 850, 850], desc: silhouette },
  ]
  const caption = 'Minimalist graphic illustration featuring a black silhouette of a person {{1}} centered against a solid, vibrant chartreuse background {{0}}. The figure is captured in a dynamic, mid-stride running pose, facing toward the left side of the frame.'
  const expected = 'Minimalist graphic illustration featuring a black silhouette of a person <silhouette_1> centered against a solid, vibrant chartreuse background <background_1>. The figure is captured in a dynamic, mid-stride running pose, facing toward the left side of the frame. ' +
    `[{"id":"background_1","bbox":[0,0,1000,1000],"desc":${JSON.stringify(background)}},{"id":"silhouette_1","bbox":[150,150,850,850],"desc":${JSON.stringify(silhouette)}}]`
  assert.equal(composeLayout('flux3', caption, elements, SQUARE, false), expected)
  assert.equal(layoutProblem('flux3', caption, elements, { edit: false, maxBoxes: 8 }), null)
})

test('flux3 ids number per noun by box left, then top; a removed element uses its source box', () => {
  const elements: LayoutElement[] = [
    { noun: 'person', box: [100, 600, 900, 900], desc: 'a' },
    { noun: 'person', box: [300, 100, 900, 400], desc: 'b' },
    { noun: 'person', box: [100, 100, 200, 400], desc: 'c' },
    { noun: 'lamp', box: [0, 0, 100, 100], desc: 'd' },
    { noun: 'lamp', box: null, desc: 'e', from: { picture: 0, box: [0, 500, 100, 600] } },
  ]
  assert.deepEqual(layoutIds(elements), ['person_3', 'person_2', 'person_1', 'lamp_1', 'lamp_2'])
})

test('flux3 edit rows say where each element comes from', () => {
  const elements: LayoutElement[] = [
    { noun: 'cup', box: [100, 100, 300, 300], desc: 'a cup' },
    { noun: 'dog', box: [500, 500, 900, 900], desc: 'a dog', from: { picture: 1, box: [0, 0, 400, 400] } },
    { noun: 'lamp', box: null, desc: 'a lamp', from: { picture: 0, box: [0, 700, 200, 800] } },
  ]
  const out = composeLayout('flux3', 'A table {{0}} with a dog {{1}}.', elements, SQUARE, true)
  assert.equal(out, 'A table <cup_1> with a dog <dog_1>. ' + JSON.stringify([
    { id: 'cup_1', from: 'target', src_bbox: null, tgt_bbox: [100, 100, 300, 300], desc: 'a cup' },
    { id: 'dog_1', from: 'ref_image_1', src_bbox: [0, 0, 400, 400], tgt_bbox: [500, 500, 900, 900], desc: 'a dog' },
    { id: 'lamp_1', from: 'ref_image_0', src_bbox: [0, 700, 200, 800], tgt_bbox: null, desc: 'a lamp' },
  ]))
})

test('moss: boxes become pixels from the canvas centre, rounded outward', () => {
  // 1344 x 1024: top 100 -> 102.4 -> 102 - 512 = -410; left 200 -> 268.8 -> 268 - 672 = -404;
  // bottom 600 -> 614.4 -> 615 - 512 = 103; right 700 -> 940.8 -> 941 - 672 = 269
  const elements: LayoutElement[] = [
    { noun: 'person', box: [100, 200, 600, 700], desc: 'a woman', label: 'character' },
    { noun: 'sign', box: [0, 0, 1000, 1000], desc: 'a sign', label: 'text', text: 'OPEN' },
    { noun: 'cup', box: [500, 500, 500.5, 500.5], desc: 'a cup' },
  ]
  const out = composeLayout('moss', 'A woman {{0}}  by a sign {{1}}.', elements, { width: 1344, height: 1024 }, false)
  assert.equal(out, JSON.stringify({
    summary: { caption: 'A woman by a sign .' },
    items: [
      { label: 'character', caption: 'a woman', bbox: [-410, -404, 103, 269] },
      // ComfyUI's MOSSImageLayoutPrompt writes a text item's words before its box
      { label: 'text', caption: 'a sign', text: 'OPEN', bbox: [-512, -672, 512, 672] },
      { label: 'object', caption: 'a cup', bbox: [0, 0, 1, 1] },
    ],
    bbox_coord_space: 'abs_centralized', bbox_format: 'yxyx',
  }))
})

test('vgl: location on a 3x3 grid and relative size by area', () => {
  const elements: LayoutElement[] = [
    { noun: 'a', box: [0, 0, 200, 200], desc: 'corner' },
    { noun: 'b', box: [400, 400, 600, 600], desc: 'middle' },
    { noun: 'c', box: [0, 400, 300, 600], desc: 'top', orientation: 'facing left', pose: 'standing' },
    { noun: 'd', box: [400, 0, 600, 300], desc: 'side' },
    { noun: 'e', box: [100, 100, 1000, 1000], desc: 'huge' },
  ]
  const parsed = JSON.parse(composeLayout('vgl', 'A scene {{0}} {{1}}.', elements, SQUARE, false))
  assert.equal(parsed.short_description, 'A scene .')
  assert.deepEqual(Object.keys(parsed), ['short_description', 'objects', 'background_setting', 'lighting', 'aesthetics', 'photographic_characteristics', 'style_medium', 'context', 'artistic_style'])
  const [a, b, c, d, e] = parsed.objects
  assert.deepEqual(a, { description: 'corner', location: 'top-left', relative_size: 'small' })
  assert.deepEqual(b, { description: 'middle', location: 'center', relative_size: 'small' })
  assert.deepEqual(c, { description: 'top', location: 'top-center', relative_size: 'small', orientation: 'facing left', pose: 'standing' })
  assert.equal(d.location, 'center-left')
  assert.equal(e.location, 'center')
  assert.equal(e.relative_size, 'large within frame')
})

test('gridBox rounds outward and stays inside the grid', () => {
  assert.deepEqual(gridBox({ x: 100, y: 50, width: 200, height: 100 }, { width: 1000, height: 500 }), [100, 100, 300, 300])
  assert.deepEqual(gridBox({ x: 1, y: 1, width: 10, height: 10 }, { width: 3, height: 3 }), [333, 333, 1000, 1000])
})

test('layoutProblem names what is wrong, one sentence', () => {
  const ok: LayoutElement = { noun: 'cat', box: [0, 0, 500, 500], desc: 'a cat' }
  const check = (elements: LayoutElement[], caption = 'A cat {{0}}.', format: 'flux3' | 'moss' | 'vgl' = 'flux3', edit = false, maxBoxes = 4) =>
    layoutProblem(format, caption, elements, { edit, maxBoxes })
  assert.equal(check([ok]), null)
  assert.equal(check([]), 'A layout needs at least one element.')
  assert.equal(check([ok, ok, ok], 'A {{0}} {{1}} {{2}}', 'flux3', false, 2), 'A layout takes at most 2 boxes; 3 were given.')
  assert.match(check([{ ...ok, noun: 'Cat2' }])!, /noun "Cat2"/)
  assert.match(check([{ ...ok, desc: ' ' }])!, /Element 0 \(cat\) has no description/)
  assert.match(check([{ ...ok, box: [0, 0, 1200, 500] }])!, /box that does not fit/)
  assert.match(check([{ ...ok, box: [500, 0, 500, 500] }])!, /box that does not fit/)
  assert.match(check([{ ...ok, box: [0, 600, 500, 500] }])!, /box that does not fit/)
  assert.equal(check([ok], 'A cat {{0}} and {{3}}.'), 'The caption cites {{3}}, but there is no element 3.')
  assert.match(check([ok], 'A cat.')!, /never cited in the caption/)
  assert.equal(check([ok], 'A cat.', 'moss'), null)
  assert.match(check([{ ...ok, box: null }])!, /removed or moved, which only an edit can do/)
  assert.match(check([{ ...ok, from: { picture: 0, box: [0, 0, 100, 100] } }])!, /removed or moved/)
  assert.match(check([{ ...ok, box: null }], 'A cat.', 'flux3', true)!, /says no picture it comes from/)
  assert.equal(check([{ ...ok, box: null, from: { picture: 0, box: [0, 0, 100, 100] } }], 'A cat.', 'flux3', true), null)
  assert.equal(check([ok], 'A cat {{0}}.', 'moss', true), 'This engine\'s layout takes no edit rows.')
})

test('layoutTokens counts every digit and JSON mark on top of the words', () => {
  assert.equal(layoutTokens('abcdefgh'), Math.ceil(8 / 4.6))
  // "[100,200]": three marks and six digits, no words
  assert.equal(layoutTokens('[100,200]'), 9)
  assert.ok(layoutTokens('{"id":"a_1","bbox":[0,0,1000,1000]}') > layoutTokens('a id bbox'))
})

test('vgl: an edit carries its change as edit_instruction beside the objects', () => {
  const elements: LayoutElement[] = [{ noun: 'person', box: [100, 300, 900, 700], desc: 'a woman in a grey bodysuit' }]
  const out = JSON.parse(composeLayout('vgl', 'Turn {{0}} to face the left edge.', elements, { width: 1024, height: 1024 }, true))
  assert.equal(out.edit_instruction, 'Turn to face the left edge.')
  assert.equal(out.short_description, 'Turn to face the left edge.')
  assert.equal(out.objects[0].location, 'center')
  assert.equal(layoutProblem('vgl', 'Turn {{0}}.', elements, { edit: true, maxBoxes: 5 }), null)
})

import { test } from 'bun:test'
import assert from 'node:assert/strict'
import * as v from 'valibot'
import { systemOneResponseSchema } from '../../src/server/judges/contract.ts'
import type { SystemOneQuestion } from '../../src/server/judges/contract.ts'
import { askSystemOne, DANGER_ZONE_HEADER, imageRefusal, imageSize, needsDangerZone, referenceRefusal, referenceUses, systemOneMultipart, systemOneUpload, type JudgeImage } from '../../src/server/judges/systemone.ts'
import { decisionsRequest } from '../../src/server/judges/decisions.ts'
import { encodeJpeg, encodePng } from '../../src/server/image-runs/thumbnail.ts'

const MIB = 1024 * 1024

/** A flat-grey RGB PNG, or one with a red square drawn into it. */
function png(width: number, height: number, square?: { left: number; top: number; size: number }): Uint8Array {
  const data = new Uint8Array(width * height * 3).fill(128)
  if (square) {
    for (let y = square.top; y < square.top + square.size; y++) {
      for (let x = square.left; x < square.left + square.size; x++) data.set([220, 20, 20], (y * width + x) * 3)
    }
  }
  return encodePng({ width, height, channels: 3, data })
}

/** A PNG with one extra chunk spliced in at `at` (negative counts from the end). */
function withChunk(bytes: Uint8Array, type: string, length: number, at: number): Uint8Array {
  const chunk = new Uint8Array(12 + length)
  new DataView(chunk.buffer).setUint32(0, length)
  chunk.set(new TextEncoder().encode(type), 4)
  const cut = at < 0 ? bytes.byteLength + at : at
  const out = new Uint8Array(bytes.byteLength + chunk.byteLength)
  out.set(bytes.subarray(0, cut))
  out.set(chunk, cut)
  out.set(bytes.subarray(cut), cut + chunk.byteLength)
  return out
}

/** A valid 300×300 PNG padded by an ancillary chunk to about `mib` MiB. */
const heavy = (name: string, mib: number): JudgeImage => ({ name, mime: 'image/png', bytes: withChunk(png(300, 300), 'tEXt', Math.round(mib * MIB), -12) })
const picture = (name: string, width = 400, height = 300): JudgeImage => ({ name, mime: 'image/png', bytes: png(width, height) })

const boxQuestion: Record<string, SystemOneQuestion> = { where: { type: 'box', instructions: 'the red square in `picture`' } }

test('picture sizes come from the PNG header or the JPEG frame, and the bytes must match the type', () => {
  assert.deepEqual(imageSize(picture('a', 640, 320)), { width: 640, height: 320 })
  const jpeg: JudgeImage = { name: 'j', mime: 'image/jpeg', bytes: encodeJpeg({ width: 320, height: 288, channels: 3, data: new Uint8Array(320 * 288 * 3).fill(90) }, 80) }
  assert.deepEqual(imageSize(jpeg), { width: 320, height: 288 })
  assert.ok('error' in imageSize({ ...jpeg, mime: 'image/png' }), 'JPEG bytes sent as a PNG')
  assert.ok('error' in imageSize({ ...picture('p'), mime: 'image/jpeg' }), 'PNG bytes sent as a JPEG')
  const animated = withChunk(png(300, 300), 'acTL', 8, 33)
  assert.match(String((imageSize({ name: 'apng', mime: 'image/png', bytes: animated }) as { error: string }).error), /animated/)
})

test('a picture outside 280–1568 px per side or over 16 MiB is refused, naming the limit', () => {
  assert.equal(imageRefusal(picture('ok', 280, 1568)), null)
  assert.match(imageRefusal(picture('small', 279, 600)) ?? '', /280 to 1568 pixels per side/)
  assert.match(imageRefusal(picture('wide', 1569, 600)) ?? '', /280 to 1568 pixels per side/)
  assert.match(imageRefusal(heavy('big', 16.5)) ?? '', /at most 16 MiB per picture/)
})

test('every picture name must be used in the state, instructions or criteria; keys never count', () => {
  const images = [picture('3f1c-photo')]
  assert.equal(referenceRefusal({ state: { photo: '3f1c-photo' }, questions: boxQuestion, images }), null)
  assert.equal(referenceRefusal({ state: 'text', questions: { same: { type: 'noul', instructions: 'Same as 3f1c-photo?' } }, images }), null)
  assert.equal(referenceRefusal({ state: 'text', questions: { pick: { type: 'choice', instructions: 'Which?', criteria: { a: '3f1c-photo', b: 'none' } } }, images }), null)
  assert.match(referenceRefusal({ state: { '3f1c-photo': 1 }, questions: boxQuestion, images }) ?? '', /not referenced/)
  assert.match(referenceRefusal({ state: { photo: 'x' }, questions: boxQuestion, images: [picture(' ')] }) ?? '', /empty name/)
  assert.match(referenceRefusal({ state: { a: '3f1c-photo' }, questions: boxQuestion, images: [...images, ...images] }) ?? '', /Two pictures/)
  assert.equal(referenceUses({ a: ['x-1 and x-1', { b: 'x-1' }], 'x-1': 'no' }, 'x-1'), 3)
})

test('the upload names each picture by its own part and refuses a request over 32 MiB, counting every use', () => {
  const made = systemOneUpload({ model: 'jev-1.14.0', state: { left: 'pic-a', right: 'pic-b' }, questions: boxQuestion, images: [picture('pic-a'), { name: 'pic-b', mime: 'image/jpeg', bytes: encodeJpeg({ width: 300, height: 300, channels: 3, data: new Uint8Array(300 * 300 * 3) }, 80) }] })
  assert.ok(made.ok)
  assert.deepEqual(made.upload.request.assets, { 'pic-a': { type: 'image', part: 'image-1', format: 'png' }, 'pic-b': { type: 'image', part: 'image-2', format: 'jpg' } })
  assert.deepEqual(made.upload.files.map(({ part, image }) => [part, image.name]), [['image-1', 'pic-a'], ['image-2', 'pic-b']])

  const four = ['h1', 'h2', 'h3', 'h4'].map((name) => heavy(name, 9))
  const total = systemOneUpload({ model: 'jev-1.14.0', state: { all: four.map((image) => image.name) }, questions: boxQuestion, images: four })
  assert.ok(!total.ok)
  assert.match(total.error, /at most 32 MiB per request/)

  const once = heavy('h1', 9)
  const expanded = systemOneUpload({ model: 'jev-1.14.0', state: { a: 'h1', b: 'h1', c: 'h1', d: 'h1' }, questions: boxQuestion, images: [once] })
  assert.ok(!expanded.ok)
  assert.match(expanded.error, /expanded request/)
})

test('the multipart body puts the JSON in `request` first and each picture in its own part, byte for byte', async () => {
  const image = picture('pic-a')
  const made = systemOneUpload({ model: 'jev-1.14.0', state: { picture: 'pic-a' }, questions: boxQuestion, images: [image] })
  assert.ok(made.ok)
  const multipart = systemOneMultipart(made.upload, 'test-boundary')
  assert.ok(multipart.ok)
  assert.equal(multipart.contentType, 'multipart/form-data; boundary=test-boundary')
  assert.ok(new TextDecoder().decode(multipart.body.subarray(0, 80)).startsWith('--test-boundary\r\nContent-Disposition: form-data; name="request"'))
  const form = await new Response(multipart.body as Uint8Array<ArrayBuffer>, { headers: { 'content-type': multipart.contentType } }).formData()
  assert.deepEqual([...form.keys()], ['request', 'image-1'])
  const request = form.get('request')
  assert.deepEqual(JSON.parse(typeof request === 'string' ? request : await request!.text()), made.upload.request)
  const file = form.get('image-1') as File
  assert.equal(file.type, 'image/png')
  assert.deepEqual(new Uint8Array(await file.arrayBuffer()), image.bytes)
})

test('the images header is needed for any picture or box question', () => {
  assert.equal(DANGER_ZONE_HEADER, 'TypeSafe-Danger-Zone-Images')
  assert.equal(needsDangerZone({ q: { type: 'noul', instructions: 'Is it day?' } }), false)
  assert.equal(needsDangerZone(boxQuestion), true)
  assert.equal(needsDangerZone({ q: { type: 'noul', instructions: 'Is it day in pic?' } }, [picture('pic')]), true)
})

test('a box answer is four fractions from the top-left with left < right and top < bottom, and a confidence', () => {
  const reply = (box: unknown, confidence: unknown = 0.9) => v.safeParse(systemOneResponseSchema, { model: 'jev-1.14.0', answers: { where: { type: 'box', box, confidence } } })
  const good = reply({ top: 0.25, bottom: 0.82, left: 0.44, right: 0.84 })
  assert.ok(good.success)
  assert.deepEqual(good.output.answers.where, { type: 'box', box: { top: 0.25, bottom: 0.82, left: 0.44, right: 0.84 }, confidence: 0.9 })
  assert.ok(!reply({ top: 0.25, bottom: 0.82, left: 0.84, right: 0.44 }).success, 'left past right')
  assert.ok(!reply({ top: 0.9, bottom: 0.1, left: 0.1, right: 0.5 }).success, 'top below bottom')
  assert.ok(!reply({ top: -0.1, bottom: 0.5, left: 0.1, right: 0.5 }).success, 'an edge outside the picture')
  assert.ok(!reply({ top: 0.1, bottom: 0.5, left: 0.1 }).success, 'a missing edge')
  assert.ok(!reply({ top: 0.1, bottom: 0.5, left: 0.1, right: 0.5 }, null).success, 'no confidence')
})

test('pictures and boxes are refused before sending without a pinned Jev or a picture to look in', async () => {
  const base = { provider: 'typesafe', label: 'test', timeoutMs: 1000, state: { picture: 'pic' } }
  const latest = await askSystemOne({ ...base, model: 'jev-latest', questions: boxQuestion, images: [picture('pic')] })
  assert.ok(!latest.ok && /jev-latest/.test(latest.error))
  const blind = await askSystemOne({ ...base, model: 'jev-1.14.0', questions: boxQuestion })
  assert.ok(!blind.ok && /needs a picture/.test(blind.error))
  const unused = await askSystemOne({ ...base, model: 'jev-1.14.0', questions: boxQuestion, images: [picture('pic'), picture('other')] })
  assert.ok(!unused.ok && /other is not referenced/.test(unused.error))
})

test('Decisions gets each picture as a named data-URL input_image after the state', () => {
  const image = picture('pic')
  const made = decisionsRequest({ model: 'gpt-6-luna', state: { picture: 'pic' }, questions: { day: { type: 'noul', instructions: 'Is it day in `picture`?' } }, images: [image] })
  assert.ok(made.ok)
  const [message] = made.body.input as { role: 'user'; content: { type: string; [key: string]: unknown }[] }[]
  assert.deepEqual(message.content.slice(0, 2), [{ type: 'input_json', data: { picture: 'pic' } }, { type: 'input_text', text: 'Picture pic:' }])
  assert.equal(message.content[2].type, 'input_image')
  assert.ok(String(message.content[2].image_url).startsWith('data:image/png;base64,iVBORw0KGgo'))
  const unused = decisionsRequest({ model: 'gpt-6-luna', state: 'text', questions: { day: { type: 'noul', instructions: 'Is it day?' } }, images: [image] })
  assert.ok(!unused.ok && /not referenced/.test(unused.error))
})

// Live: AISTUDIO_JUDGE_IMAGE names a configured System One judge provider (Conductor running); AISTUDIO_JUDGE_IMAGE_MODEL a pinned Jev.
const liveJudge = process.env['AISTUDIO_JUDGE_IMAGE'] ?? ''

test.skipIf(!liveJudge)('judge:image — a box around the red square of a two-panel picture', async () => {
    // left panel flat grey, right panel grey with a red square at x 500–699, y 100–299 of 800×400
    const image: JudgeImage = { name: 'b7e1c0d2-two-panel', mime: 'image/png', bytes: png(800, 400, { left: 500, top: 100, size: 200 }) }
    const result = await askSystemOne({
      provider: liveJudge, model: process.env['AISTUDIO_JUDGE_IMAGE_MODEL'] ?? 'jev-1.14.0', label: 'judge:image test', timeoutMs: 120_000,
      state: { picture: image.name, layout: 'Two panels side by side: the left one empty, the right one with a red square.' },
      questions: { square: { type: 'box', instructions: 'the red square in `picture`' }, visible: { type: 'noul', instructions: 'Is there a red square in `picture`?' } },
      images: [image],
    })
    assert.ok(result.ok, result.ok ? '' : result.error)
    const answer = result.answers.square
    assert.equal(answer.type, 'box')
    if (answer.type !== 'box') return
    const { top, bottom, left, right } = answer.box
    for (const edge of [top, bottom, left, right]) assert.ok(edge >= 0 && edge <= 1, `edge ${edge} outside [0,1]`)
    assert.ok(left < right && top < bottom, JSON.stringify(answer.box))
  })

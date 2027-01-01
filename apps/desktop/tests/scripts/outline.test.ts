import { test } from 'bun:test'
import { askedFrom, askedWords, outlineEntries, outlineProblem } from '../../src/plugins/video/scripts/domain/outline.ts'
import { aspectCanvas, canvasFrom, canvasName, canvasProblem } from '../../src/plugins/video/scripts/domain/canvas.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('the size asked is read from the user\'s words: the request first, then the drive\'s goal, else what was asked before', () => {
  const asked = askedFrom(['Make an 8 scene story about two thieves, 3 minutes long.', 'Make the whole script as takes.'])
  assert(asked?.scenes === 8 && asked.seconds === 180 && asked.shots === null && asked.words.includes('8 scene'), JSON.stringify(asked))
  // a goal that states shots adds them; the request's scenes stay
  const both = askedFrom(['Eight scenes, please.', 'Make it in 30 shots.'])
  assert(both?.scenes === 8 && both.shots === 30, JSON.stringify(both))
  // nothing stated: what was asked before stays
  assert(askedFrom(['Make it darker.'], asked) === asked)
  assert(askedFrom(['Make it darker.']) === undefined)
  // "2 more scenes" is no size of the whole story
  assert(askedFrom(['Add 2 more scenes.']) === undefined)
  // words someone says never count
  assert(askedFrom(['She says "give me 5 scenes" and leaves.']) === undefined)
})

test('the outline has as many scenes as the user asked for, or says why not', () => {
  const asked = { scenes: 3, shots: null, seconds: null, words: 'three scenes' }
  assert(outlineProblem([{ title: 'A' }, { title: 'B' }, { title: 'C' }], asked) === null)
  const short = outlineProblem([{ title: 'A' }], asked)
  assert(short?.includes('3 scenes') && short.includes('has 1'), String(short))
  assert(outlineProblem([{ title: 'A' }], undefined) === null, 'no number asked: any outline')
  assert(askedWords({ scenes: 8, shots: null, seconds: 180, words: '' }) === '8 scenes, about 3 minutes')
  assert(askedWords({ scenes: null, shots: 1, seconds: 45, words: '' }) === '1 shot, 45 seconds')
  assert(askedWords(undefined) === null)
})

test('the outline marks a scene written once the script has a scene at its place', () => {
  const outline = [{ id: 'a', title: 'The door', what: 'She comes home.' }, { id: 'b', title: 'The kitchen', what: 'They argue.' }]
  const entries = outlineEntries({ scenes: [{ id: 'sc1' }] as never, memory: { plan: [], notes: [], outline } })
  assert(entries.map((one) => `${one.number}${one.written ? 'w' : '-'}`).join() === '1w,2-', JSON.stringify(entries))
  assert(outlineEntries({ scenes: [], memory: undefined }).length === 0)
})

test('a canvas is one of H3\'s aspects at the Fast or Full edge, or an exact size within H3\'s limits', () => {
  const full = canvasFrom('16:9 full')
  assert('canvas' in full && full.canvas.width === 1344 && full.canvas.height === 768, JSON.stringify(full))
  const fast = canvasFrom('16:9')
  assert('canvas' in fast && fast.canvas.width === 1216 && fast.canvas.height === 704, JSON.stringify(fast))
  const tall = canvasFrom('9:16 at 1344')
  assert('canvas' in tall && tall.canvas.width === 768 && tall.canvas.height === 1344, JSON.stringify(tall))
  const square = canvasFrom('square')
  const own = aspectCanvas('1:1', 'fast')
  assert('canvas' in square && square.canvas.width === own.width && square.canvas.height === own.height, JSON.stringify(square))
  const exact = canvasFrom('1344x768')
  assert('canvas' in exact && exact.canvas.width === 1344, JSON.stringify(exact))
  assert('error' in canvasFrom('1350x768'), 'not a multiple of 32')
  assert('error' in canvasFrom('1920x1088'), 'over H3\'s area')
  assert('error' in canvasFrom('wide and pretty'), 'names no canvas')
  assert(canvasProblem({ width: 1216, height: 704 }) === null && canvasProblem({ width: 128, height: 704 }) !== null)
  assert(canvasName(aspectCanvas('16:9', 'full')) === '16:9 Full' && canvasName({ width: 1216, height: 704 }) === '16:9 Fast' && canvasName({ width: 640, height: 640 }) === null)
})

test('videos and clips asked of a script are its shots; a ceiling is no size to hold the story to', () => {
  const clips = askedFrom(['Make it as 12 clips.'])
  assert(clips?.shots === 12 && clips.scenes === null, JSON.stringify(clips))
  // shots stated as shots win over videos
  assert(askedFrom(['Make 9 shots, 3 videos each of them looping.'])?.shots === 9)
  assert(askedFrom(['Up to 6 scenes.']) === undefined, 'a ceiling is left to the writer')
  assert(askedFrom(['She films 10 videos of her cat.']) === undefined, 'a number inside the story')
})

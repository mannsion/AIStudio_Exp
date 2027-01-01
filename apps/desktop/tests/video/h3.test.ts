import { test } from 'bun:test'
import {
  cameraPhrase, cameraWordsIn, describedSpeech, h3Canvas, h3Clip, h3Frames, h3FitSize, h3GuideFrame, h3Problems, h3SecondsOf, h3SpeechBudget, h3SpokenWords, h3TailFrames, h3TaskOf, h3Warnings, H3_CAMERA, H3_CONTINUE_FRAMES, H3_FPS, H3_LANGUAGES, H3_LIMITS, H3_MAX_PIXELS, isCameraMoveSentence,
} from '../../src/lib/video/h3.ts'
import type { H3Clip, H3Words } from '../../src/lib/video/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const clipOf = (over: Partial<H3Clip> = {}): H3Clip => ({ ...h3Clip('frames', 5, { width: 1344, height: 768 }), ...over })
const wordsOf = (over: Partial<H3Words> = {}): H3Words => ({
  style: 'Cinematic.', shots: [{ id: 's1', at: 0, text: 'A fox crosses a field.' }], speakers: [], lines: [], soundscape: '', music: '', summary: '', embeddings: [], raw: null, ...over,
})
const picture = (key: string, name = key) => ({ key, name, notes: '', retention: 'fully_preserved' as const })

test('describedSpeech: a voice described without its words, in a camera shot or a line\'s action', () => {
  assert(describedSpeech(wordsOf()) === null, 'a fox crossing a field says nothing')
  const over = describedSpeech(wordsOf({ shots: [{ id: 's1', at: 0, text: 'Her voice comes over the hangar speakers as the lights climb.' }] }))
  assert(over?.where === 'shot 1' && over.text === 'Her voice', JSON.stringify(over))
  const orders = describedSpeech(wordsOf({ shots: [{ id: 's1', at: 0, text: 'The chief is shouting orders across the deck.' }] }))
  assert(orders?.text === 'shouting orders', JSON.stringify(orders))
  const line = describedSpeech(wordsOf({ lines: [{ id: 'l1', speaker: 'S1', language: 'English', words: 'Clear me for launch.', shot: 1, voiceover: true, action: 'her voice coming over the hangar speakers' }] }))
  assert(line?.where === "line 1's action" && line.text === 'her voice', JSON.stringify(line))
  assert(h3Warnings({ seconds: 5, continueFrom: null }, wordsOf({ shots: [{ id: 's1', at: 0, text: 'Radio chatter fills the cockpit.' }] })).some((warning) => warning.includes('gibberish')), 'warned')
})

test('H3 frames sit on the 17k+5 grid, clamped to 4-15 s, and match Film\'s counts', () => {
  assert(h3Frames(5) === 124 && h3Frames(4) === 107 && h3Frames(15) === 362 && h3Frames(10) === 243)
  for (const seconds of [4, 4.5, 5, 7.5, 10, 12.3, 15]) assert(h3Frames(seconds) % 17 === 5 && h3Frames(seconds) >= Math.round(seconds * H3_FPS), String(seconds))
  assert(h3Frames(1) === 107 && h3Frames(99) === 362 && h3Frames(Number.NaN) === 124)
  assert(Math.abs(h3SecondsOf(124) - 124 / 24) < 1e-9)
  assert(H3_CONTINUE_FRAMES === 22)
})

test('a guide lands on its frame; the end and beyond are the last frame', () => {
  assert(h3GuideFrame(0, 5) === 0 && h3GuideFrame(2, 5) === 48 && h3GuideFrame(5, 5) === 123 && h3GuideFrame(99, 5) === 123 && h3GuideFrame(-1, 5) === 0)
})

test('canvases: short edge 768, multiples of 32, within the area cap', () => {
  const size = (aspect: Parameters<typeof h3Canvas>[0], picture?: { width: number; height: number }) => { const { width, height } = h3Canvas(aspect, picture); return `${width}x${height}` }
  assert(size('16:9') === '1344x768' && size('9:16') === '768x1344' && size('4:3') === '1024x768' && size('3:4') === '768x1024')
  assert(size('3:2') === '1152x768' && size('2:3') === '768x1152')
  // 1024 x 1024 is over the cap
  assert(size('1:1') === '992x992')
  // 21:9 shrinks its short edge until it fits
  assert(size('21:9') === '1472x640')
  // auto follows the picture, else 16:9
  assert(size('auto') === '1344x768' && size('auto', { width: 1080, height: 1920 }) === '768x1344' && size('auto', { width: 500, height: 500 }) === '992x992')
  const tall = h3Canvas('auto', { width: 1000, height: 2000 })
  assert(tall.height > tall.width && tall.width * tall.height <= H3_MAX_PIXELS && tall.width % 32 === 0 && tall.height % 32 === 0)
})

test('a custom size is snapped to 32 and brought within the cap with its ratio', () => {
  const fit = (width: number, height: number) => { const size = h3FitSize({ width, height }); return `${size.width}x${size.height}` }
  assert(fit(1344, 768) === '1344x768' && fit(1000, 500) === '992x512' && fit(10, 10) === '32x32')
  assert(fit(1024, 1024) === '992x992')
  const big = h3FitSize({ width: 4000, height: 2000 })
  assert(big.width * big.height <= H3_MAX_PIXELS && big.width % 32 === 0 && big.height % 32 === 0 && big.width === big.height * 2)
})

test('the task follows the references: pictures, videos or audio make it the reference model', () => {
  const none = { pictures: [], videos: [], audios: [] }
  assert(h3TaskOf(none) === 'frames')
  assert(h3TaskOf({ ...none, pictures: [picture('p')] }) === 'references')
  assert(h3TaskOf({ ...none, videos: [{ key: 'v', use: 'edit', audio: false, notes: '', retention: 'fully_preserved' }] }) === 'references')
  assert(h3TaskOf({ ...none, audios: [{ key: 'a', use: 'music', speaker: null, notes: '', retention: 'reference' }] }) === 'references')
})

test('a clip that can render has no problems', () => {
  assert(h3Problems(clipOf(), wordsOf()).length === 0)
  assert(h3Problems(clipOf({ first: 'a', last: 'b', guides: [{ key: 'g', at: 2 }] }), wordsOf()).length === 0)
})

test('counts over the limits are named', () => {
  const pictures = Array.from({ length: H3_LIMITS.pictures + 1 }, (_, index) => picture(`p${index}`))
  const problems = h3Problems(clipOf({ task: 'references', pictures }), wordsOf())
  assert(problems.some((problem) => problem.includes('at most 9 reference pictures')), problems.join('\n'))
  // twelve files in all, whatever their kinds
  const mixed = clipOf({
    task: 'references', pictures: pictures.slice(0, 9),
    videos: Array.from({ length: 3 }, (_, index) => ({ key: `v${index}`, use: 'reference' as const, audio: false, notes: '', retention: 'weak_reference' as const })),
    audios: [{ key: 'a', use: 'music', speaker: null, notes: '', retention: 'reference' }],
  })
  assert(h3Problems(mixed, wordsOf()).some((problem) => problem.includes('at most 12 reference files')))
  const guides = Array.from({ length: 9 }, (_, index) => ({ key: `g${index}`, at: index / 2 }))
  assert(h3Problems(clipOf({ guides }), wordsOf()).some((problem) => problem.includes('at most 8 guide pictures')))
  const videos = Array.from({ length: 4 }, (_, index) => ({ key: `v${index}`, use: 'reference' as const, audio: false, notes: '', retention: 'weak_reference' as const }))
  assert(h3Problems(clipOf({ task: 'references', videos }), wordsOf()).some((problem) => problem.includes('at most 3 reference videos')))
})

test('the reference model cannot hold an exact frame, but continues a clip', () => {
  const problems = h3Problems(clipOf({ task: 'references', pictures: [picture('p')], first: 'f', last: 'l' }), wordsOf())
  assert(problems.length === 1 && problems[0]!.startsWith('The reference model cannot hold an exact frame') && problems[0]!.includes('an exact first frame and an exact last frame'), problems.join('\n'))
  // a continued clip holds on the reference model (its last frames pinned at 0, beside it as a reference video)
  assert(h3Problems(clipOf({ task: 'references', pictures: [picture('p')], continueFrom: { key: 'c', audio: true } }), wordsOf()).length === 0)
  // without references the same parts are fine
  assert(h3Problems(clipOf({ first: 'f', continueFrom: { key: 'c', audio: true } }), wordsOf()).length === 0)
})

test('a reference video\'s tail is cut to H3\'s 17k+5 grid', () => {
  assert(h3TailFrames(124) === 124 && h3TailFrames(130) === 124 && h3TailFrames(362) === 362 && h3TailFrames(361) === 345 && h3TailFrames(3) === 5)
})

test('a guide outside the clip, a length out of range, a control with nothing to follow', () => {
  assert(h3Problems(clipOf({ guides: [{ key: 'g', at: 9 }] }), wordsOf()).some((problem) => problem.includes('outside the clip')))
  assert(h3Problems(clipOf({ seconds: 20 }), wordsOf()).some((problem) => problem.includes('4 to 15 seconds')))
  assert(h3Problems(clipOf({ control: { type: 'inpaint', source: { kind: 'video', key: 'v' }, mask: '', strength: 1, start: 0, end: 1 } }), wordsOf()).some((problem) => problem.startsWith('Inpaint needs a mask')))
  assert(h3Problems(clipOf({ control: { type: 'pose', source: { kind: 'rig', rig: { width: 832, height: 480, keys: [] } }, strength: 1, start: 0, end: 1 } }), wordsOf()).some((problem) => problem.includes('no poses')))
  assert(h3Problems(clipOf({ control: { type: 'depth', source: { kind: 'video', key: '', preprocess: true }, strength: 1, start: 0, end: 1 } }), wordsOf()).some((problem) => problem.includes('needs a video')))
})

test('words: empty, shots and lines outside the clip, tags that name nothing', () => {
  assert(h3Problems(clipOf(), wordsOf({ shots: [{ id: 's', at: 0, text: '  ' }] })).some((problem) => problem.startsWith('Say what happens')))
  // the raw prompt stands in for the fields
  assert(h3Problems(clipOf(), wordsOf({ shots: [], raw: 'my own prompt' })).length === 0)
  const late = wordsOf({ shots: [{ id: 's1', at: 0, text: 'a' }, { id: 's2', at: 6, text: 'b' }], lines: [{ id: 'l', speaker: 'S1', language: 'English', words: 'Hi', shot: 3, voiceover: false }] })
  const problems = h3Problems(clipOf(), late)
  assert(problems.some((problem) => problem.includes('Shot 2 cuts in at 6 s')) && problems.some((problem) => problem.includes('in shot 3, but the clip has 2 shots')), problems.join('\n'))
  const tags = h3Problems(clipOf({ task: 'references', pictures: [picture('p', 'June')] }), wordsOf({ shots: [{ id: 's', at: 0, text: '{{june}} meets {{Nobody}}.' }] }))
  assert(tags.length === 1 && tags[0]!.includes('{{Nobody}}'), tags.join('\n'))
})

test('camera phrases follow MiniMax\'s vocabulary', () => {
  assert(cameraPhrase('Push In', 'small', 'slow') === 'The camera pushes in with small amplitude at slow speed.')
  assert(cameraPhrase('Pan Left') === 'The camera pans left.' && cameraPhrase('Tilt Up', null, 'fast') === 'The camera tilts up at fast speed.')
  assert(cameraPhrase('Static Shot', 'large') === 'The camera holds still.')
  for (const move of H3_CAMERA.moves) assert(cameraPhrase(move).startsWith('The camera ') && cameraPhrase(move).endsWith('.'), move)
  assert(H3_CAMERA.moves.length === 20)
})

test('speech: 2.5 words a second less a quiet second at each end (two at the start of a continued clip), and what may make a clip worse', () => {
  assert(h3SpeechBudget(15, false) === 32 && h3SpeechBudget(15, true) === 30 && h3SpeechBudget(5, false) === 7 && h3SpeechBudget(4, true) === 2, 'budgets')
  const line = (words: string, shot = 1) => ({ id: words, speaker: 'S1', language: 'English', words, shot, voiceover: false })
  assert(h3SpokenWords(wordsOf({ lines: [line('one two three'), line('  four  ')] })) === 4)
  const quiet = h3Warnings(clipOf({ seconds: 5 }), wordsOf({ soundscape: 'Wind.', lines: [line('Hello there.')] }))
  assert(quiet.length === 0, quiet.join('\n'))
  const over = h3Warnings(clipOf({ seconds: 5 }), wordsOf({ soundscape: 'Wind.', lines: [line('one two three four five six seven eight')] }))
  assert(over.length === 1 && over[0]!.includes('8 words') && over[0]!.includes('about 7'), over.join('\n'))
  const continued = h3Warnings(clipOf({ seconds: 5, continueFrom: { key: 'take:t', audio: true } }), wordsOf({ soundscape: 'Wind.', lines: [line('one two three four five six')] }))
  assert(continued.length === 1 && continued[0]!.includes('about 5') && continued[0]!.includes('two seconds'), continued.join('\n'))
  const quoted = h3Warnings(clipOf(), wordsOf({ shots: [{ id: 's', at: 0, text: 'She turns and says "get out of here" to him.' }] }))
  assert(quoted.length === 1 && quoted[0]!.includes('subtitles'), quoted.join('\n'))
  assert(h3Warnings(clipOf(), wordsOf({ shots: [{ id: 's', at: 0, text: 'A neon sign reads "OPEN ALL NIGHT" above the door.' }] })).length === 0, 'visible text in quotes is fine')
  const silent = h3Warnings(clipOf(), wordsOf({ lines: [line('Hi.')] }))
  assert(silent.length === 1 && silent[0]!.includes('mumbled'), silent.join('\n'))
  assert(h3Warnings(clipOf(), wordsOf({ raw: 'anything', lines: [line('Hi.')] })).length === 0, 'a prompt written by hand is the user\'s')
})

test('a 15 s clip snapped to the grid (362 frames, 15.08 s) renders; past it does not', () => {
  assert(h3Problems(clipOf({ seconds: 362 / 24 }), wordsOf()).length === 0, 'the grid\'s longest length renders')
  assert(h3Problems(clipOf({ seconds: 15.08 }), wordsOf()).length === 0, 'as the session stores it')
  assert(h3Problems(clipOf({ seconds: 15.2 }), wordsOf()).some((text) => text.includes('4 to 15 seconds')), 'longer is refused')
})

test('h3Warnings: words naming what should be absent warn once per field', () => {
  const fires = h3Warnings(clipOf(), wordsOf({ style: 'Cinematic, no music.', soundscape: 'Wind, without people or crowd.', music: 'No score at all.', shots: [{ id: 's', at: 0, text: 'A fox runs, no subtitles, no text.' }] }))
  assert(fires.length === 4, fires.join('\n'))
  assert(fires[0]!.startsWith('The style says "no music": H3 has no negative prompt'), fires[0])
  assert(fires.some((text) => text.startsWith('The soundscape says "without people"')), fires.join('\n'))
  assert(fires.some((text) => text.startsWith('The music says "No score"') && text.endsWith('Leave the music empty for none.')), fires.join('\n'))
  assert(fires.some((text) => text.startsWith('Shot 1 says "no subtitles"')), fires.join('\n'))
  assert(h3Warnings(clipOf(), wordsOf({ style: 'Cinematic, quiet.', soundscape: 'Wind.', music: 'A slow cello.' })).length === 0, 'a clean prompt gets none')
  assert(h3Warnings(clipOf(), wordsOf({ style: 'no music', raw: 'anything' })).length === 0, 'a raw prompt gets none')
})

test('h3Warnings: picture-prompt wording in a shot', () => {
  const article = h3Warnings(clipOf(), wordsOf({ shots: [{ id: 's', at: 0, text: 'The woman from {{June}} climbs the stair.' }] }))
  assert(article.length === 1 && article[0]!.includes('"The woman from {{June}}"') && article[0]!.includes('"{{June}} climbs the stair"'), article.join('\n'))
  const only = h3Warnings(clipOf(), wordsOf({ shots: [{ id: 's', at: 0, text: 'A hall, one person only, appears only once.' }] }))
  assert(only.length === 1 && only[0]!.includes('"one person only"') && only[0]!.includes('picture-prompt wording'), only.join('\n'))
  assert(h3Warnings(clipOf(), wordsOf({ shots: [{ id: 's', at: 0, text: '{{June}} climbs the stair.' }] })).length === 0, 'the tag as the subject is fine')
  assert(h3Warnings(clipOf(), wordsOf({ raw: 'the man from {{June}}, one person only', shots: [] })).length === 0, 'a raw prompt gets none')
})

test('cameraWordsIn maps the camera words prose uses to H3\'s table, each move once, in the order named', () => {
  const moves = (text: string) => JSON.stringify(cameraWordsIn(text).map((item) => item.move))
  // ordinary prose needs no camera word: a verb with its direction, a zoom or dolly, a named move
  assert(moves('Zoom in on her face.') === '["Zoom In"]', moves('Zoom in on her face.'))
  assert(moves('Dolly in on the letter.') === '["Push In"]', moves('Dolly in on the letter.'))
  assert(moves('Push in on the letter.') === '["Push In"]', moves('Push in on the letter.'))
  assert(moves('Pans left across the room.') === '["Pan Left"]', moves('Pans left across the room.'))
  assert(moves('Tilts up to the sky.') === '["Tilt Up"]', moves('Tilts up to the sky.'))
  assert(moves('A tracking shot follows June down the stair.') === '["Tracking Shot"]', moves('A tracking shot follows June down the stair.'))
  assert(moves('Handheld, close on the actor.') === '["Shake Slightly"]', moves('Handheld, close on the actor.'))
  assert(moves('The camera pushes in as June walks; it then pans left.') === '["Push In","Pan Left"]', moves('The camera pushes in as June walks; it then pans left.'))
  // the camera's own forms, each move once, in the order named
  assert(moves('The camera dollies in slowly.') === '["Push In"]', moves('The camera dollies in slowly.'))
  assert(moves('The camera pulls back to reveal the street.') === '["Pull Out"]', moves('The camera pulls back to reveal the street.'))
  assert(moves('The camera pans left across the room.') === '["Pan Left"]', moves('The camera pans left across the room.'))
  assert(moves('The camera trucks right with the cart.') === '["Truck Right"]', moves('The camera trucks right with the cart.'))
  assert(moves('The camera tilts up to the sky.') === '["Tilt Up"]', moves('The camera tilts up to the sky.'))
  assert(moves('The camera pedestals down to the floor.') === '["Pedestal Down"]', moves('The camera pedestals down to the floor.'))
  assert(moves('The camera orbits her slowly.') === '["Arc Shot"]', moves('The camera orbits her slowly.'))
  assert(moves('The camera follows him down the corridor.') === '["Tracking Shot"]', moves('The camera follows him down the corridor.'))
  assert(moves('The camera holds still.') === '["Static Shot"]', moves('The camera holds still.'))
  assert(moves('The camera is static.') === '["Static Shot"]', moves('The camera is static.'))
  assert(moves('POV of the courier.') === '["POV"]', moves('POV of the courier.'))
  assert(moves('The camera rolls counterclockwise.') === '["Roll Counterclockwise"]', moves('The camera rolls counterclockwise.'))
  assert(moves('Roll clockwise.') === '["Roll Clockwise"]', moves('Roll clockwise.'))
  assert(moves('The camera shakes strongly.') === '["Shake Strongly"]', moves('The camera shakes strongly.'))
  assert(moves('The camera pushes in, then pushes in again.') === '["Push In"]', moves('The camera pushes in, then pushes in again.'))
  assert(moves('The camera pushes in, then pans left.') === '["Push In","Pan Left"]', moves('The camera pushes in, then pans left.'))
  assert(cameraWordsIn('The camera pushes in, then pans left.')[0]!.found === 'pushes in')
})

test('cameraWordsIn: a bare everyday word (pan, track, truck, orbit, static, holds still) is a move only in a camera sentence', () => {
  const moves = (text: string) => JSON.stringify(cameraWordsIn(text).map((item) => item.move))
  assert(moves('Put the pan left on the stove.') === '[]', moves('Put the pan left on the stove.'))
  assert(moves('The track left the station.') === '[]', moves('The track left the station.'))
  assert(moves('The truck left the depot.') === '[]', moves('The truck left the depot.'))
  assert(moves('The moon orbits the earth.') === '[]', moves('The moon orbits the earth.'))
  assert(moves('Static noise hisses.') === '[]', moves('Static noise hisses.'))
  assert(moves('She holds still as the door opens.') === '[]', moves('She holds still as the door opens.'))
  assert(moves('He saw it from her point of view.') === '[]', moves('He saw it from her point of view.'))
  assert(moves('The waves roll in.') === '[]', moves('The waves roll in.'))
})

test('cameraWordsIn: pull out and pull back are a move in a camera sentence or where the sentence ends; push in is not one before an object', () => {
  const moves = (text: string) => JSON.stringify(cameraWordsIn(text).map((item) => item.move))
  assert(moves('She pulls out a knife.') === '[]', moves('She pulls out a knife.'))
  assert(moves('He pulls back the curtain.') === '[]', moves('He pulls back the curtain.'))
  assert(moves('She pushes in the door.') === '[]', moves('She pushes in the door.'))
  assert(moves('June turns, then pulls out.') === '["Pull Out"]', moves('June turns, then pulls out.'))
  assert(moves('The camera pulls back.') === '["Pull Out"]', moves('The camera pulls back.'))
  assert(moves('The camera pushes in the door.') === '["Push In"]', moves('The camera pushes in the door.'))
  assert(moves('She pushes in.') === '["Push In"]', moves('She pushes in.'))
})

test('isCameraMoveSentence: a camera move as cameraPhrase writes it, not a camera placement', () => {
  assert(isCameraMoveSentence(cameraPhrase('Push In', 'small', 'slow')))
  assert(isCameraMoveSentence('The camera holds still.'))
  assert(!isCameraMoveSentence('The camera is behind June at a low angle.'))
  assert(!isCameraMoveSentence('June stands at the till.'))
})

test('H3 speaks eleven languages stably', () => {
  assert(H3_LANGUAGES.length === 11 && H3_LANGUAGES.includes('Chinese') && H3_LANGUAGES.includes('Spanish') && !H3_LANGUAGES.includes('Dutch'))
})

test('h3Warnings: a shot with two camera moves warns once; so does a music field that names only a mood', () => {
  const twice = h3Warnings(clipOf(), wordsOf({ shots: [{ id: 's', at: 0, text: 'The camera pushes in, then pans left.' }] }))
  assert(twice.length === 1 && twice[0] === 'Shot 1 names two camera moves (pushes in, pans left): H3 follows one move per shot; keep one.', twice.join('\n'))
  // shot 1's blocking carries a camera move too: its own move and the shot's make two
  const blocked = h3Warnings(clipOf(), wordsOf({ blocking: { sentences: ['The camera pushes in with small amplitude at slow speed.'] }, shots: [{ id: 's', at: 0, text: 'The camera pans left.' }] }))
  assert(blocked.some((text) => text === 'Shot 1 names two camera moves (pushes in, pans left): H3 follows one move per shot; keep one.'), blocked.join('\n'))
  const mood = h3Warnings(clipOf(), wordsOf({ music: 'Eerie and tense.' }))
  assert(mood.length === 1 && mood[0] === 'The music names a mood (eerie): H3 reads instruments, tempo and genre; say what plays.', mood.join('\n'))
  assert(h3Warnings(clipOf(), wordsOf({ music: 'A tense piano.' })).length === 0, 'a music word makes it music')
})

test('h3Warnings: a line in a language H3 does not speak stably, and traditional Chinese', () => {
  const lines = [
    { id: 'l1', speaker: 'S1', language: 'English', words: 'Hi.', shot: 1, voiceover: false },
    { id: 'l2', speaker: 'S1', language: 'Dutch', words: 'Hallo.', shot: 1, voiceover: false },
    { id: 'l3', speaker: 'S2', language: 'Chinese', words: '這是我們的國家', shot: 1, voiceover: false },
    { id: 'l4', speaker: 'S2', language: 'Chinese', words: '这是我们的国家', shot: 1, voiceover: false },
  ]
  const warnings = h3Warnings(clipOf(), wordsOf({ soundscape: 'Wind.', lines }))
  assert(warnings.length === 2, warnings.join('\n'))
  assert(warnings[0] === 'Line 2 is in Dutch: H3 speaks 11 languages stably (Arabic, Chinese, English, French, German, Italian, Japanese, Korean, Portuguese, Russian, Spanish); other languages vary.', warnings[0])
  assert(warnings[1] === 'Line 3 is Chinese and uses traditional characters (這 們 國): Chinese must be simplified.', warnings[1])
})

test('h3Warnings: the speech budget names our measurement, and a line marked cutoff is not counted against it', () => {
  const over = h3Warnings(clipOf({ seconds: 5 }), wordsOf({ soundscape: 'Wind.', lines: [{ id: 'l', speaker: 'S1', language: 'English', words: 'one two three four five six seven eight', shot: 1, voiceover: false }] }))
  assert(over.length === 1 && over[0]!.includes('8 words') && over[0]!.includes('(our measurement: 2.5 words a second; the official example reaches 3.5)'), over.join('\n'))
  const closing = h3Warnings(clipOf({ seconds: 5 }), wordsOf({ soundscape: 'Wind.', lines: [{ id: 'c', speaker: 'S1', language: 'English', words: 'one two three four five six seven eight nine', shot: 1, voiceover: false, cutoff: true }] }))
  assert(closing.length === 0, closing.join('\n'))
})

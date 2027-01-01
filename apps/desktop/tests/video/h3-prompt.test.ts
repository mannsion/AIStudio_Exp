import { test } from 'bun:test'
import { h3Clip } from '../../src/lib/video/h3.ts'
import { alignmentLine, baseSections, h3ReferenceLabels, h3SummaryTasks, h3SpokenLine, h3VideoSoundKey, namedSections, offscreenSpeaker, renderH3Prompt, stagingSentences, timeMark } from '../../src/lib/video/h3-prompt.ts'
import type { H3Clip, H3Staging, H3Words } from '../../src/lib/video/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function same(actual: string, expected: string) {
  if (actual !== expected) throw new Error(`Expected:\n${expected}\n\nGot:\n${actual}`)
}

const clipOf = (over: Partial<H3Clip> = {}): H3Clip => ({ ...h3Clip('frames', 5, { width: 1344, height: 768 }), ...over })
const wordsOf = (over: Partial<H3Words> = {}): H3Words => ({
  style: 'Cinematic, live-action', shots: [{ id: 's1', at: 0, text: 'A fox crosses a snowy field.' }], speakers: [], lines: [], soundscape: 'Wind and soft steps.', music: '', summary: '', embeddings: [], raw: null, ...over,
})

const BODY = 'integrated_multimodal_description: [Shot 1] Cinematic, live-action. A fox crosses a snowy field.\n\noverall_soundscape: Wind and soft steps.\n\nnon_diegetic_music: N/A'

test('words only (T2VA): the three base fields, N/A for empty music', () => {
  same(renderH3Prompt(clipOf(), wordsOf()), BODY)
})

test('a first picture (I2VA), a last picture (L2VA) and both (FL2VA) add Film\'s alignment line', () => {
  same(renderH3Prompt(clipOf({ first: 'a' }), wordsOf()), `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n${BODY}`)
  same(renderH3Prompt(clipOf({ last: 'b' }), wordsOf()), `How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the 5.17-second mark of the target video.\n\n${BODY}`)
  same(renderH3Prompt(clipOf({ first: 'a', last: 'b' }), wordsOf()), `How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the 5.17-second mark of the target video.\n\n${BODY}`)
  assert(alignmentLine({ first: false, last: false }, 5) === null)
})

test('the shared pieces write what Film writes', () => {
  same(baseSections({ description: '[Shot 1] x', sound: '', music: 'Strings.' }), 'integrated_multimodal_description: [Shot 1] x\n\noverall_soundscape: Quiet room tone continues throughout.\n\nnon_diegetic_music: Strings.')
  same(baseSections({ description: '[Shot 1] x', sound: '', music: '', silent: true }), 'integrated_multimodal_description: [Shot 1] x\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A')
  same(namedSections([['summary', 'a'], ['retention_analysis', 'b']]), 'summary:\na\n\nretention_analysis:\nb')
  assert(timeMark(0) === '00:00.000' && timeMark(3) === '00:03.000' && timeMark(4.5) === '00:04.500' && timeMark(65.25) === '01:05.250')
})

test('style embeddings are the last line of the prompt, after the sound fields; the style opens shot 1 as before', () => {
  const prompt = renderH3Prompt(clipOf(), wordsOf({ embeddings: ['minimaxh3_bullet_time', 'embedding:minimaxh3_dark_magic'] }))
  same(prompt, `${BODY}\nembedding:minimaxh3_bullet_time embedding:minimaxh3_dark_magic`)
  assert(prompt.includes('[Shot 1] Cinematic, live-action. A fox'), prompt)
})

test('several shots with dialogue and a voiceover: cuts, first mentions, lips closed', () => {
  const words = wordsOf({
    style: 'Warm film look.',
    shots: [
      { id: 'a', at: 0, text: 'Mara stands at the door.' },
      { id: 'b', at: 3, text: 'a close-up of her hands' },
      { id: 'c', at: 4.5, text: 'cuts to the street outside.' },
    ],
    speakers: [{ id: 'S1', voice: 'A low-voiced woman in her fifties' }, { id: 'S2', voice: 'A young boy' }],
    lines: [
      { id: 'l1', speaker: 'S1', language: 'English', words: 'Is anyone there?', shot: 1, voiceover: false },
      { id: 'l2', speaker: 'S1', language: 'English', words: 'Hello.', shot: 2, voiceover: false },
      { id: 'l3', speaker: 'S2', language: 'English', words: 'Time to go.', shot: 3, voiceover: true },
    ],
    soundscape: 'Rain.', music: 'Slow cello.',
  })
  same(renderH3Prompt(clipOf(), words), [
    'integrated_multimodal_description: [Shot 1] Warm film look. Mara stands at the door. A low-voiced woman in her fifties (S1) says: <d>[English] Is anyone there?</d>',
    '[Shot 2] At 00:03.000, the camera cuts to a close-up of her hands. (S1) says: <d>[English] Hello.</d>',
    '[Shot 3] At 00:04.500, cuts to the street outside. A young boy (S2) says in an off-screen voiceover: <d>[English] Time to go.</d> while their lips remain completely closed.',
  ].join(' ') + '\n\noverall_soundscape: Rain.\n\nnon_diegetic_music: Slow cello.')
})

test('on the frames task {{Name}} is the picture\'s name with its notes on first mention', () => {
  const june = { key: 'p', name: 'June', notes: 'a woman with grey hair', retention: 'fully_preserved' as const }
  const prompt = renderH3Prompt(clipOf({ pictures: [june] }), wordsOf({ shots: [{ id: 's', at: 0, text: '{{June}} waves. Later {{june}} sits.' }] }))
  assert(prompt.includes('[Shot 1] Cinematic, live-action. June (a woman with grey hair) waves. Later June sits.'), prompt)
})

test('references: labels number pictures, videos, then audio with each video\'s soundtrack first', () => {
  const clip = refsClip()
  const labels = h3ReferenceLabels(clip)
  assert(labels.p1 === '<Picture 1>' && labels.p2 === '<Picture 2>' && labels.v1 === '<Video 1>' && labels.v2 === '<Video 2>', JSON.stringify(labels))
  // v1 has no sound, v2 has: its soundtrack is Audio 1, the standalone voice Audio 2
  assert(labels[h3VideoSoundKey('v2')] === '<Audio 1>' && !(h3VideoSoundKey('v1') in labels) && labels.a1 === '<Audio 2>', JSON.stringify(labels))
  assert(h3SummaryTasks(clip).join(' + ') === 'reference generation + video editing + audio reference')
})

function refsClip(): H3Clip {
  return clipOf({
    task: 'references',
    pictures: [
      { key: 'p1', name: 'June', notes: 'a woman with grey hair', retention: 'fully_preserved' },
      { key: 'p2', name: 'the clock shop', notes: '', retention: 'weak_reference' },
    ],
    videos: [
      { key: 'v1', use: 'edit', audio: false, notes: '', retention: 'partially_preserved' },
      { key: 'v2', use: 'structure', audio: true, notes: 'a slow walk', retention: 'attribute_transfer' },
    ],
    audios: [{ key: 'a1', use: 'voice', speaker: 'S1', notes: 'June\'s voice', retention: 'fully_copy' }],
  })
}

test('references: the six sections with subjects, a task prefix, retention and the speaker as a subject', () => {
  const words = wordsOf({
    style: 'Soft daylight.',
    shots: [{ id: 's', at: 0, text: '{{June}} walks into {{the clock shop}}.' }],
    speakers: [{ id: 'S1', voice: 'June' }],
    lines: [{ id: 'l', speaker: 'S1', language: 'English', words: 'It is late.', shot: 1, voiceover: false }],
    summary: 'June visits the shop', soundscape: 'Ticking clocks.', music: '',
  })
  same(renderH3Prompt(refsClip(), words), [
    'subject_definitions:',
    '<Subject 1> is June in <Picture 1>, a woman with grey hair.',
    '<Subject 2> is the clock shop in <Picture 2>.',
    '<Video 1> is the source video to edit.',
    '<Video 2> is a video whose motion and structure the clip follows: a slow walk.',
    '<Audio 1> is the soundtrack of <Video 2>.',
    '<Audio 2> is the voice-timbre reference for <Subject 1> (S1).',
    '',
    'summary:',
    '[reference generation + video editing + audio reference] The target video is an edited version of <Video 1>. June visits the shop.',
    '',
    'retention_analysis:',
    '<Subject 1> (appears in [Shot 1]): fully_preserved - a woman with grey hair.',
    '<Subject 2> (appears in [Shot 1]): weak_reference - it is followed loosely.',
    '<Video 1> (edit source): partially_preserved - its main features are kept and details may change.',
    '<Video 2> (motion and structure): attribute_transfer - a slow walk.',
    '<Audio 1>: reference - the voices and sounds of <Video 2> carry on without being copied.',
    '<Audio 2>: fully_copy - June\'s voice.',
    '',
    'detailed_description:',
    'Soft daylight.',
    '[Shot 1] <Subject 1> walks into <Subject 2>. <Subject 1> (S1) says: <d>[English] It is late.</d>',
    '',
    'overall_soundscape:',
    'Ticking clocks.',
    '',
    'non_diegetic_music:',
    'N/A',
  ].join('\n'))
})

test('references: keyframe completion for guides, a continued clip is a video continuation', () => {
  const clip = clipOf({ task: 'references', videos: [{ key: 'v', use: 'continue', audio: false, notes: '', retention: 'fully_preserved' }], guides: [{ key: 'g', at: 2 }] })
  assert(h3SummaryTasks(clip).join(' + ') === 'video continuation + keyframe completion')
  assert(renderH3Prompt(clip, wordsOf()).includes('summary:\n[video continuation + keyframe completion] A fox crosses a snowy field.\n'))
})

test('the raw prompt wins, an empty one does not', () => {
  same(renderH3Prompt(clipOf({ first: 'a' }), wordsOf({ raw: 'Exactly this.\n' })), 'Exactly this.\n')
  same(renderH3Prompt(clipOf(), wordsOf({ raw: '   ' })), BODY)
})

test('a named speaker goes by the name, the voice said once after it; a line\'s action comes before "says"; a line ends on its own punctuation', () => {
  const prompt = renderH3Prompt(clipOf(), wordsOf({
    shots: [{ id: 's1', at: 0, text: 'June stands behind the counter.' }, { id: 's2', at: 3, text: 'a close-up of the door' }],
    speakers: [{ id: 'S1', name: 'June', voice: 'a woman in her thirties with a low, warm voice.' }, { id: 'S2', voice: 'A gravelly old man' }],
    lines: [
      { id: 'l1', speaker: 'S1', language: 'English', words: 'We are closed', shot: 1, voiceover: false, action: 'looks up from the till' },
      { id: 'l2', speaker: 'S2', language: 'English', words: 'Not for me.', shot: 2, voiceover: false },
      { id: 'l3', speaker: 'S1', language: 'English', words: 'Then come in!', shot: 2, voiceover: false, action: 'steps back' },
    ],
  }))
  assert(prompt.includes('[Shot 1] Cinematic, live-action. June stands behind the counter. June (S1), a woman in her thirties with a low, warm voice, looks up from the till and says: <d>[English] We are closed.</d>'), prompt)
  assert(prompt.includes('A gravelly old man (S2) says: <d>[English] Not for me.</d> June (S1) steps back and says: <d>[English] Then come in!</d>'), prompt)
  const capital = renderH3Prompt(clipOf(), wordsOf({
    speakers: [{ id: 'S1', name: 'June', voice: 'A woman with a low voice' }],
    lines: [{ id: 'l', speaker: 'S1', language: 'English', words: 'Come back tomorrow.', shot: 1, voiceover: false, action: 'shakes her head and turns away' }],
  }))
  assert(capital.includes('June (S1), a woman with a low voice, shakes her head and turns away, and says: <d>[English] Come back tomorrow.</d>'), capital)
})

test('a line placed inside its shot (`after`) is said between the shot\'s sentences in playback order; a voice still comes with its first line said', () => {
  const prompt = renderH3Prompt(clipOf(), wordsOf({
    shots: [{ id: 's1', at: 0, text: 'June counts the till. A knock rattles the door. She walks over and opens it' }],
    speakers: [{ id: 'S1', name: 'June', voice: 'a woman with a low voice' }, { id: 'S2', name: 'Tom', voice: 'a hoarse man' }],
    lines: [
      { id: 'l2', speaker: 'S2', language: 'English', words: 'Just one bag?', shot: 1, voiceover: false, after: 3 },
      { id: 'l1', speaker: 'S1', language: 'English', words: 'We are closed', shot: 1, voiceover: false, action: 'looks up', after: 2 },
      { id: 'l0', speaker: 'S1', language: 'English', words: 'Nearly done.', shot: 1, voiceover: false, after: 0 },
    ],
  }))
  assert(prompt.includes('[Shot 1] Cinematic, live-action. June (S1), a woman with a low voice, says: <d>[English] Nearly done.</d> June counts the till. A knock rattles the door. June (S1) looks up and says: <d>[English] We are closed.</d> She walks over and opens it. Tom (S2), a hoarse man, says: <d>[English] Just one bag?</d>'), prompt)
  // a line past the shot's last sentence, or with no place, comes after the whole text as before
  const late = renderH3Prompt(clipOf(), wordsOf({ speakers: [{ id: 'S1', name: 'June', voice: 'a low voice' }], lines: [{ id: 'l', speaker: 'S1', language: 'English', words: 'Hi.', shot: 1, voiceover: false, after: 9 }] }))
  assert(late.includes('A fox crosses a snowy field. June (S1), a low voice, says: <d>[English] Hi.</d>'), late)
})

test('h3SpokenLine: a named speaker with voice and action, lower-cased voice after the name, closing period added', () => {
  const line = { who: 'June', id: 'S1', voice: 'A low warm voice.', action: 'climbs the stair', words: 'Come on', language: ' ', voiceover: false }
  assert(h3SpokenLine(line) === 'June (S1), a low warm voice, climbs the stair and says: <d>[English] Come on.</d>', h3SpokenLine(line))
  assert(h3SpokenLine({ ...line, voice: '', words: 'Wait!' }) === 'June (S1) climbs the stair and says: <d>[English] Wait!</d>')
})

test('h3SpokenLine: an action with its own "and" takes a comma before "and says"', () => {
  const text = h3SpokenLine({ who: 'June', id: 'S1', voice: '', action: 'turns and smiles', words: 'Hi.', language: 'English', voiceover: false })
  assert(text === 'June (S1) turns and smiles, and says: <d>[English] Hi.</d>', text)
})

test('h3SpokenLine: a nameless speaker is the voice, capital kept, and starts the sentence', () => {
  const text = h3SpokenLine({ who: '', id: 'S2', voice: 'a deep gruff voice', action: '', words: 'Stop.', language: 'English', voiceover: false })
  assert(text === 'A deep gruff voice (S2) says: <d>[English] Stop.</d>', text)
  assert(h3SpokenLine({ who: '', id: 'S2', voice: '', action: '', words: 'Stop.', language: 'English', voiceover: false }) === '(S2) says: <d>[English] Stop.</d>')
})

test('h3SpokenLine: a voiceover keeps the lips closed', () => {
  const text = h3SpokenLine({ who: '<Subject 1>', id: 'S1', voice: '', action: '', words: 'I remember', language: 'French', voiceover: true })
  assert(text === '<Subject 1> (S1) says in an off-screen voiceover: <d>[French] I remember.</d> while their lips remain completely closed.', text)
})

const stagingOf = (over: Partial<H3Staging> = {}): H3Staging => ({
  camera: { place: 'behind', height: 'low', of: '{{Aya}}' },
  placements: [{ name: '{{Aya}}', spot: 'foreground', facing: 'away from camera' }, { name: 'The Gundam', spot: 'far end', facing: 'camera' }],
  move: { who: '{{Aya}}', direction: 'away from camera', toward: 'the Gundam' },
  ...over,
})
const plain = (text: string) => text.replace(/\{\{\s*([^{}]+?)\s*\}\}/g, '$1')

test('stagingSentences: the camera first, each placement, then the move', () => {
  const sentences = stagingSentences(stagingOf(), plain)
  assert(sentences.length === 4, sentences.join('|'))
  assert(sentences[0] === 'The camera is behind Aya at a low angle.', sentences[0])
  assert(sentences[1] === 'Aya stands in the foreground, facing away from the camera.', sentences[1])
  assert(sentences[2] === 'The Gundam stands at the far end of the frame, facing the camera.', sentences[2])
  assert(sentences[3] === 'Aya moves away from the camera toward the Gundam.', sentences[3])
})

test('stagingSentences: camera places, heights and a camera with nothing to be beside', () => {
  const camera = (place: H3Staging['camera']['place'], height: H3Staging['camera']['height'], of: string | null) => stagingSentences(stagingOf({ camera: { place, height, of }, placements: [], move: { who: '', direction: 'none', toward: null } }), plain)
  assert(camera('in front', 'eye', 'the mech')[0] === 'The camera is in front of the mech at eye level.')
  assert(camera('inside', 'eye', 'the cockpit')[0] === 'The camera is inside the cockpit at eye level.')
  assert(camera('left side', 'high', 'Aya')[0] === 'The camera is at the left side of Aya at a high angle.')
  assert(camera('above', 'high', 'Aya')[0] === 'The camera is above Aya at a high angle.')
  assert(camera('below', 'low', 'Aya')[0] === 'The camera is below Aya at a low angle.')
  assert(camera('right side', 'eye', 'Aya')[0] === 'The camera is at the right side of Aya at eye level.')
  assert(camera('behind', 'low', null)[0] === 'The camera is at a low angle, behind.')
  assert(camera('in front', 'eye', null).length === 1)
})

test('stagingSentences: every spot and facing, off screen, and no sentence for a move of none', () => {
  const placed = (spot: H3Staging['placements'][number]['spot'], facing: H3Staging['placements'][number]['facing']) => stagingSentences(stagingOf({ placements: [{ name: 'Aya', spot, facing }], move: { who: 'Aya', direction: 'none', toward: null } }), plain)[1]
  assert(placed('left', 'frame left') === 'Aya stands on the left of the frame, facing frame left.')
  assert(placed('centre', 'frame right') === 'Aya stands in the centre of the frame, facing frame right.')
  assert(placed('right', 'camera') === 'Aya stands on the right of the frame, facing the camera.')
  assert(placed('background', 'away from camera') === 'Aya stands in the background, facing away from the camera.')
  assert(placed('off screen', 'camera') === 'Aya is off screen.')
  assert(stagingSentences(stagingOf({ move: { who: 'Aya', direction: 'none', toward: null } }), plain).length === 3)
})

test('stagingSentences: something worn goes into its wearer\'s sentence, never a sentence of its own', () => {
  const sentences = stagingSentences(stagingOf({ placements: [{ name: 'Aya', spot: 'foreground', facing: 'away from camera' }, { name: 'Pilot suit', spot: 'off screen', facing: 'camera', worn: 'Aya' }, { name: 'Boots', spot: 'off screen', facing: 'camera', worn: 'aya' }] }), plain)
  assert(sentences[1] === 'Aya, in Pilot suit and Boots, stands in the foreground, facing away from the camera.', sentences[1])
  assert(sentences.length === 3, sentences.join('|'))
})

test('stagingSentences: someone inside a vehicle, and a camera "of" that repeats its place', () => {
  const seated = stagingSentences(stagingOf({ camera: { place: 'in front', height: 'low', of: 'front of The Gundam' }, placements: [{ name: 'Aya', spot: 'centre', facing: 'camera', in: 'The Gundam' }], move: { who: '', direction: 'none', toward: null } }), plain)
  assert(seated[0] === 'The camera is in front of The Gundam at a low angle.', seated[0])
  assert(seated[1] === 'Aya is inside The Gundam, in the centre of the frame, facing the camera.', seated[1])
  assert(seated.length === 2, seated.join('|'))
})

test('stagingSentences: every direction, with and without a target', () => {
  const moved = (direction: H3Staging['move']['direction'], toward: string | null) => stagingSentences(stagingOf({ placements: [], move: { who: 'the mech', direction, toward } }), plain)[1]
  assert(moved('left to right', null) === 'The mech moves from left to right.')
  assert(moved('right to left', null) === 'The mech moves from right to left.')
  assert(moved('toward camera', null) === 'The mech moves toward the camera.')
  assert(moved('up', null) === 'The mech moves up.')
  assert(moved('down', null) === 'The mech moves down.')
  assert(moved('away from camera', 'Aya') === 'The mech moves away from the camera toward Aya.')
})

test('staging opens shot 1 before its own words and after the style; later shots are untouched', () => {
  const staging = stagingOf()
  // `people` names the cast: Aya has no line, so she stays silent after her shot's words; The Gundam is not a person
  const prompt = renderH3Prompt(clipOf(), wordsOf({ staging, people: ['Aya'], shots: [{ id: 'a', at: 0, text: 'Aya runs.' }, { id: 'b', at: 3, text: 'a close-up of her hands' }] }))
  const opening = 'The camera is behind Aya at a low angle. Aya stands in the foreground, facing away from the camera. The Gundam stands at the far end of the frame, facing the camera. Aya moves away from the camera toward the Gundam.'
  assert(prompt.includes(`[Shot 1] Cinematic, live-action. ${opening} Aya runs. Aya stays silent. [Shot 2]`), prompt)
  assert(prompt.includes('[Shot 2] At 00:03.000, the camera cuts to a close-up of her hands'), prompt)
  same(renderH3Prompt(clipOf(), wordsOf({ staging: null })), BODY)
})

test('staging on the references task: in the detailed description whole, in the summary without the move', () => {
  const clip = clipOf({ task: 'references', videos: [{ key: 'v', use: 'continue', audio: false, notes: '', retention: 'fully_preserved' }] })
  const prompt = renderH3Prompt(clip, wordsOf({ staging: stagingOf(), summary: 'Aya runs' }))
  const camera = 'The camera is behind Aya at a low angle. Aya stands in the foreground, facing away from the camera. The Gundam stands at the far end of the frame, facing the camera.'
  assert(prompt.includes(`summary:\n[video continuation] ${camera} Aya runs.\n`), prompt)
  // the references task writes the style as its own line above the camera shots
  assert(prompt.includes(`Cinematic, live-action.\n[Shot 1] ${camera} Aya moves away from the camera toward the Gundam. A fox crosses a snowy field.`), prompt)
})

test('offscreenSpeaker names a voice from off screen', () => {
  assert(offscreenSpeaker('June') === 'the off-screen voice of June')
})

test('blocking sentences open shot 1 where the staging goes; a person in frame with no line "stays silent" after the shot\'s words', () => {
  const june = { key: 'p', name: 'June', notes: 'a woman with grey hair', retention: 'fully_preserved' as const }
  const prompt = renderH3Prompt(clipOf({ pictures: [june] }), wordsOf({
    blocking: { sentences: ['{{June}} stands at the till, facing the camera.', 'The camera is behind {{June}} at a low angle.'] },
    shots: [{ id: 's', at: 0, text: 'She counts the coins.' }],
    soundscape: 'Rain.',
  }))
  same(prompt, [
    'integrated_multimodal_description: [Shot 1] Cinematic, live-action. June (a woman with grey hair) stands at the till, facing the camera. The camera is behind June at a low angle. She counts the coins. June stays silent.',
    '',
    'overall_soundscape: Rain.',
    '',
    'non_diegetic_music: N/A',
  ].join('\n'))
})

test('blocking wins over staging when both exist; the staging is not written', () => {
  const staging = stagingOf({ placements: [], move: { who: '', direction: 'none', toward: null } })
  same(renderH3Prompt(clipOf(), wordsOf({ blocking: { sentences: ['A van waits at the kerb.'] }, staging, soundscape: 'Rain.' })), [
    'integrated_multimodal_description: [Shot 1] Cinematic, live-action. A van waits at the kerb. A fox crosses a snowy field.',
    '',
    'overall_soundscape: Rain.',
    '',
    'non_diegetic_music: N/A',
  ].join('\n'))
})

test('blocking on the references task: in the detailed description, and in the summary without its camera move', () => {
  const june = { key: 'p', name: 'June', notes: 'a woman with grey hair', retention: 'fully_preserved' as const }
  const clip = clipOf({ task: 'references', pictures: [june], videos: [{ key: 'v', use: 'continue', audio: false, notes: '', retention: 'fully_preserved' }] })
  const prompt = renderH3Prompt(clip, wordsOf({
    style: 'Soft daylight.',
    blocking: { sentences: ['{{June}} stands at the till.', 'The camera pushes in with small amplitude at slow speed.'] },
    shots: [{ id: 's', at: 0, text: 'She counts the coins.' }],
    summary: 'June waits for the bell',
    soundscape: 'Rain.',
  }))
  assert(prompt.includes('summary:\n[reference generation + video continuation] <Subject 1> stands at the till. June waits for the bell.\n\n'), prompt)
  assert(prompt.includes('detailed_description:\nSoft daylight.\n[Shot 1] <Subject 1> stands at the till. The camera pushes in with small amplitude at slow speed. She counts the coins. <Subject 1> stays silent.\n\n'), prompt)
})

test('embeddings are the last line on the references task too, after non_diegetic_music', () => {
  const prompt = renderH3Prompt(refsClip(), wordsOf({ embeddings: ['minimaxh3_truman_show'] }))
  assert(prompt.endsWith('non_diegetic_music:\nN/A\nembedding:minimaxh3_truman_show'), prompt)
  assert(!prompt.includes('[Shot 1] embedding:'), prompt)
})

test('h3SpokenLine: a joint line is said together by its ids; a line across a cut or to the clip\'s end is marked in its tag', () => {
  assert(h3SpokenLine({ who: 'June and Max', id: 'S1,S2', voice: '', action: '', words: 'Wait for us', language: 'English', voiceover: false, joint: true }) === 'June and Max (S1,S2) say together: <d>[English] Wait for us.</d>')
  assert(h3SpokenLine({ who: '', id: 'S1,S2', voice: '', action: '', words: 'Wait', language: 'English', voiceover: false, joint: true }) === '(S1,S2) say together: <d>[English] Wait.</d>')
  assert(h3SpokenLine({ who: 'June', id: 'S1', voice: '', action: '', words: 'Keep going', language: 'English', voiceover: false, crossesCut: true }) === 'June (S1) says: <scenetrans><d>[English] Keep going.</d><scenetrans>')
  assert(h3SpokenLine({ who: 'June', id: 'S1', voice: '', action: '', words: 'We are going to the', language: 'English', voiceover: false, cutoff: true }) === 'June (S1) says: <d>[English] We are going to the<|cutoff|></d>')
  assert(h3SpokenLine({ who: 'the off-screen voice of June', id: 'S1', voice: '', action: '', words: 'The bus is late', language: 'English', voiceover: true, visible: 'June' }) === 'The off-screen voice of June (S1) says in an off-screen voiceover: <d>[English] The bus is late.</d> while June\'s lips remain completely closed.')
})

test('a joint line is said by its speakers together: their names when all have one, else their ids', () => {
  const lines = [{ id: 'l', speaker: 'S1', with: ['S2'], language: 'English', words: 'Wait for us', shot: 1, voiceover: false }]
  const named = renderH3Prompt(clipOf(), wordsOf({ speakers: [{ id: 'S1', name: 'June', voice: 'a low warm voice' }, { id: 'S2', name: 'Max', voice: 'a boy' }], lines }))
  assert(named.includes('[Shot 1] Cinematic, live-action. A fox crosses a snowy field. June and Max (S1,S2) say together: <d>[English] Wait for us.</d>'), named)
  const unnamed = renderH3Prompt(clipOf(), wordsOf({ speakers: [{ id: 'S1', voice: 'a low voice' }, { id: 'S2', name: 'Max', voice: 'a boy' }], lines }))
  assert(unnamed.includes('A fox crosses a snowy field. (S1,S2) say together: <d>[English] Wait for us.</d>'), unnamed)
})

test('a line across a cut takes <scenetrans> at both sides of its tag; one that runs to the clip\'s end closes with <|cutoff|> inside it', () => {
  const prompt = renderH3Prompt(clipOf(), wordsOf({
    speakers: [{ id: 'S1', name: 'June', voice: 'a low voice' }],
    shots: [{ id: 'a', at: 0, text: 'A fox crosses a snowy field.' }, { id: 'b', at: 3, text: 'A close-up of the gate.' }],
    lines: [
      { id: 'l1', speaker: 'S1', language: 'English', words: 'Keep going', shot: 1, voiceover: false, crossesCut: true },
      { id: 'l2', speaker: 'S1', language: 'English', words: 'We are going to the', shot: 2, voiceover: false, cutoff: true },
    ],
  }))
  assert(prompt.includes('A fox crosses a snowy field. June (S1), a low voice, says: <scenetrans><d>[English] Keep going.</d><scenetrans> [Shot 2] At 00:03.000, the camera cuts to a close-up of the gate. June (S1) says: <d>[English] We are going to the<|cutoff|></d>'), prompt)
})

test('a voiceover by someone in frame is their voice from off screen, lips closed where they are seen; out of frame, or nameless, it keeps the old form', () => {
  const speakers = [{ id: 'S1', name: 'June', voice: 'a low warm voice' }]
  const lines = [{ id: 'l', speaker: 'S1', language: 'English', words: 'The bus is late', shot: 1, voiceover: true }]
  const inFrame = renderH3Prompt(clipOf(), wordsOf({ speakers, lines, blocking: { sentences: ['{{June}} stands at the till.'] }, soundscape: 'Rain.' }))
  assert(inFrame.includes('[Shot 1] Cinematic, live-action. June stands at the till. A fox crosses a snowy field. The off-screen voice of June (S1), a low warm voice, says in an off-screen voiceover: <d>[English] The bus is late.</d> while June\'s lips remain completely closed.'), inFrame)
  const away = renderH3Prompt(clipOf(), wordsOf({ speakers, lines, soundscape: 'Rain.' }))
  assert(away.includes('June (S1), a low warm voice, says in an off-screen voiceover: <d>[English] The bus is late.</d> while their lips remain completely closed.'), away)
  const narrator = renderH3Prompt(clipOf(), wordsOf({ speakers: [{ id: 'S1', voice: 'A low warm narrator' }], lines, soundscape: 'Rain.' }))
  assert(narrator.includes('A low warm narrator (S1) says in an off-screen voiceover: <d>[English] The bus is late.</d> while their lips remain completely closed.'), narrator)
})

test('a person in frame with no line in the clip "stays silent" once; `people` limits the notice to the cast', () => {
  const words = wordsOf({
    speakers: [{ id: 'S1', name: 'June', voice: 'a low voice' }],
    lines: [{ id: 'l', speaker: 'S1', language: 'English', words: 'Closing time.', shot: 2, voiceover: false }],
    shots: [{ id: 'a', at: 0, text: 'The shop is quiet.' }, { id: 'b', at: 3, text: 'a close-up of the till' }],
    blocking: { sentences: ['{{June}} stands at the till.', '{{Max}} sits by the door.'] },
    soundscape: 'Rain.',
  })
  assert(renderH3Prompt(clipOf(), words).includes('[Shot 1] Cinematic, live-action. June stands at the till. Max sits by the door. The shop is quiet. Max stays silent. [Shot 2] At 00:03.000, the camera cuts to a close-up of the till. June (S1), a low voice, says: <d>[English] Closing time.</d>'), renderH3Prompt(clipOf(), words))
  assert(!renderH3Prompt(clipOf(), { ...words, people: ['June'] }).includes('stays silent'), 'only the cast is named')
})

test('a voice reference speaks for the subject its speaker is when a picture names it, else for the speaker', () => {
  const unbound = renderH3Prompt(clipOf({ task: 'references', audios: [{ key: 'a', use: 'voice', speaker: 'S2', notes: 'a gravel voice', retention: 'reference' }] }), wordsOf({ shots: [{ id: 's', at: 0, text: 'A man speaks.' }] }))
  assert(unbound.includes('subject_definitions:\n<Audio 1> is the voice-timbre reference for speaker S2.\n\n'), unbound)
  assert(unbound.includes('<Audio 1>: reference - a gravel voice.'), unbound)
})

test('a music reference is "music to follow" in its definition and "reference - music to follow" in retention', () => {
  const prompt = renderH3Prompt(clipOf({ task: 'references', audios: [{ key: 'm', use: 'music', speaker: null, notes: 'a slow piano', retention: 'reference' }] }), wordsOf())
  assert(prompt.includes('<Audio 1> is music to follow: a slow piano.'), prompt)
  assert(prompt.includes('<Audio 1>: reference - music to follow.'), prompt)
})

test('pinned first and last frames on the references task name their picture and shot in retention; a number outside the pictures writes nothing', () => {
  const words = wordsOf({ shots: [{ id: 's1', at: 0, text: '{{June}} waits.' }, { id: 's2', at: 3, text: 'a close-up of the clock' }] })
  const pinned = renderH3Prompt(refsClip(), words, { first: 3, last: 4 })
  assert(pinned.includes('<Picture 3> ([Shot 1] first frame): fully_preserved - the exact opening frame.\n'), pinned)
  assert(pinned.includes('<Picture 4> ([Shot 2] last frame): fully_preserved - the exact closing frame.\n'), pinned)
  const outside = renderH3Prompt(refsClip(), words, { first: 9, last: null })
  assert(!outside.includes('first frame') && !outside.includes('last frame'), outside)
  assert(!renderH3Prompt(refsClip(), words).includes('first frame'), 'no pins, no line')
  same(renderH3Prompt(clipOf({ first: 'a' }), wordsOf(), { first: 1 }), renderH3Prompt(clipOf({ first: 'a' }), wordsOf()))
})

test('an empty soundscape is quiet room tone, N/A only when the words are silent; empty music stays N/A', () => {
  const quiet = 'overall_soundscape: Quiet room tone continues throughout.\n\nnon_diegetic_music: N/A'
  assert(renderH3Prompt(clipOf(), wordsOf({ soundscape: '' })).endsWith(quiet), 'frames')
  assert(renderH3Prompt(refsClip(), wordsOf({ soundscape: ' ' })).includes('overall_soundscape:\nQuiet room tone continues throughout.\n\nnon_diegetic_music:\nN/A'), 'references')
  const silent = { ...wordsOf({ soundscape: '' }), silent: true } as H3Words
  assert(renderH3Prompt(clipOf(), silent).endsWith('overall_soundscape: N/A\n\nnon_diegetic_music: N/A'), 'silent frames')
  assert(renderH3Prompt(refsClip(), silent).includes('overall_soundscape:\nN/A\n'), 'silent references')
})

test('references: pinned first and last frames are defined, retained and named in the shot text', () => {
  const words = wordsOf({ shots: [{ id: 's1', at: 0, text: '{{June}} waits' }] })
  const prompt = renderH3Prompt(refsClip(), words, { first: 3, last: 4 })
  assert(prompt.includes('<Picture 3> is the first frame of [Shot 1], the exact picture the shot opens on.\n<Picture 4> is the last frame of [Shot 1], the exact picture the shot ends on.\n'), prompt)
  assert(prompt.includes('<Picture 3> ([Shot 1] first frame): fully_preserved'), prompt)
  assert(prompt.includes('<Picture 4> ([Shot 1] last frame): fully_preserved'), prompt)
  assert(prompt.includes('[Shot 1] The shot begins from <Picture 3>. <Subject 1> waits. The shot ends on <Picture 4>.'), prompt)
  assert(prompt.split('The shot begins from').length === 2 && prompt.split('The shot ends on').length === 2, 'once each')
  // one pin alone writes only its own sentences
  const first = renderH3Prompt(refsClip(), words, { first: 3 })
  assert(first.includes('The shot begins from <Picture 3>.') && !first.includes('The shot ends on'), first)
})

test('references: a speaker with a reference picture is its subject; a voiceover keeps the form; a speaker without one keeps the name', () => {
  const june = { key: 'p1', name: 'June', notes: '', retention: 'fully_preserved' as const }
  const clip = clipOf({ task: 'references', pictures: [june] })
  const speakers = [{ id: 'S1', name: 'June', voice: 'a low warm voice' }, { id: 'S2', name: 'Max', voice: 'a boy' }]
  const prompt = renderH3Prompt(clip, wordsOf({ speakers, lines: [
    { id: 'a', speaker: 'S1', language: 'English', words: 'Hello.', shot: 1, voiceover: false },
    { id: 'b', speaker: 'S2', language: 'English', words: 'Hi.', shot: 1, voiceover: false },
  ] }))
  assert(prompt.includes('<Subject 1> (S1), a low warm voice, says: <d>[English] Hello.</d> Max (S2), a boy, says: <d>[English] Hi.</d>'), prompt)
  const over = renderH3Prompt(clip, wordsOf({ speakers, blocking: { sentences: ['{{June}} stands still.'] }, lines: [{ id: 'a', speaker: 'S1', language: 'English', words: 'Late.', shot: 1, voiceover: true }] }))
  assert(over.includes('<Subject 1> (S1), a low warm voice, says in an off-screen voiceover: <d>[English] Late.</d>'), over)
})

test('h3SpokenLine: ellipses become commas (a full stop at the end), emoji go, repeated punctuation shrinks', () => {
  const say = (words: string, cutoff = false) => h3SpokenLine({ who: 'June', id: 'S1', voice: '', action: '', words, language: 'English', voiceover: false, cutoff })
  assert(say('Wait... what?!?! No!!! \u{1F602}') === 'June (S1) says: <d>[English] Wait, what?! No!</d>', say('Wait... what?!?! No!!! \u{1F602}'))
  assert(say('Well\u2026 maybe\u2026') === 'June (S1) says: <d>[English] Well, maybe.</d>', say('Well\u2026 maybe\u2026'))
  assert(say('Really...?') === 'June (S1) says: <d>[English] Really?</d>', say('Really...?'))
  assert(say('We are going to...', true) === 'June (S1) says: <d>[English] We are going to<|cutoff|></d>', say('We are going to...', true))
})

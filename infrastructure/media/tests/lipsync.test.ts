import { test } from 'bun:test'
import { deepStrictEqual, equal, throws } from 'node:assert/strict'
import { buildPlan, validateSpec } from '../lib/ffmpeg/args.ts'
import { SpecError } from '../lib/ffmpeg/names.ts'
import { dialogName, lipsyncPlan, parseRhubarb, rhubarbFailure } from '../lib/rhubarb/lipsync.ts'

/** The `lipsync` op: Rhubarb's argv, the dialog file, and the readers of its JSON and machine-readable events (no binary run). */

test('lipsync argv: json format, dialog file beside the output, machine-readable and quiet, the input last', () => {
  const plan = lipsyncPlan({ op: 'lipsync', input: 'speech.wav', dialog: ' Sign here\r\nand I am gone. ', output: 'speech.json' }, '/scratch/j1')
  deepStrictEqual(plan.args, ['-f', 'json', '-d', '/scratch/j1/speech.dialog.txt', '--machineReadable', '-q', '/scratch/j1/speech.wav'])
  deepStrictEqual(plan.dialog, { name: 'speech.dialog.txt', text: 'Sign here\nand I am gone.\n' })
  equal(plan.output, 'speech.json')
})

test('lipsync argv: no dialog file without text; the phonetic recognizer', () => {
  const plan = lipsyncPlan({ op: 'lipsync', input: 'a.wav', dialog: '   ', recognizer: 'phonetic', output: 'cues.json' }, '/s/j')
  deepStrictEqual(plan.args, ['-f', 'json', '-r', 'phonetic', '--machineReadable', '-q', '/s/j/a.wav'])
  equal(plan.dialog, null)
  equal(dialogName('x.JSON'), 'x.dialog.txt')
})

test('lipsync specs are checked; buildPlan refuses it (Rhubarb, not FFmpeg)', () => {
  const spec = { op: 'lipsync', input: 'a.wav', output: 'a.json' } as const
  validateSpec(spec)
  throws(() => buildPlan(spec, { dir: '/s' }), SpecError)
  throws(() => validateSpec({ ...spec, input: 'a.mp4' }), /\.wav or \.ogg/)
  throws(() => validateSpec({ ...spec, output: 'a.txt' }), /\.json/)
  throws(() => validateSpec({ ...spec, input: '../a.wav' }), SpecError)
  throws(() => validateSpec({ ...spec, dialog: 'x'.repeat(2001) }), /2000/)
  throws(() => validateSpec({ ...spec, recognizer: 'whisper' as 'phonetic' }), /recognizer/)
})

test('Rhubarb JSON becomes cues with shapes, seconds and the duration', () => {
  const stdout = JSON.stringify({
    metadata: { soundFile: '/s/j/a.wav', duration: 1.27 },
    mouthCues: [{ start: 0, end: 0.12, value: 'X' }, { start: 0.12, end: 0.31, value: 'A' }, { start: 0.31, end: 0.6, value: 'D' }, { start: 0.6, end: 1.27, value: 'X' }],
  })
  deepStrictEqual(parseRhubarb(stdout), {
    durationMs: 1270,
    cues: [{ start: 0, end: 0.12, shape: 'X' }, { start: 0.12, end: 0.31, shape: 'A' }, { start: 0.31, end: 0.6, shape: 'D' }, { start: 0.6, end: 1.27, shape: 'X' }],
  })
})

test('Rhubarb JSON without a duration ends at the last cue; bad cues are refused', () => {
  equal(parseRhubarb(JSON.stringify({ mouthCues: [{ start: 0, end: 0.5, value: 'B' }] })).durationMs, 500)
  throws(() => parseRhubarb('not json'), /no JSON/)
  throws(() => parseRhubarb('{}'), /mouthCues/)
  throws(() => parseRhubarb(JSON.stringify({ mouthCues: [{ start: 0, end: 0.1, value: 'Q' }] })), /unknown mouth shape/)
  throws(() => parseRhubarb(JSON.stringify({ mouthCues: [{ start: 0.2, end: 0.1, value: 'A' }] })), /valid times/)
  throws(() => parseRhubarb(JSON.stringify({ mouthCues: [{ start: 0, end: 0.3, value: 'A' }, { start: 0.2, end: 0.4, value: 'B' }] })), /before the one before/)
})

test('a failure event\'s reason is read from the machine-readable stderr', () => {
  const stderr = [
    '{"type":"start","file":"a.wav","log":{"level":"Info","message":"Application startup."}}',
    '{"type":"failure","file":"a.wav","reason":"Error processing file a.wav.\\nUnsupported audio format."}',
  ].join('\n')
  equal(rhubarbFailure(stderr), 'Error processing file a.wav.\nUnsupported audio format.')
  equal(rhubarbFailure('plain text\n{"type":"success"}'), null)
})

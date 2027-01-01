import { test } from 'bun:test'
import { deepStrictEqual, equal, throws } from 'node:assert/strict'
import { buildPlan, specInputs, validateSpec } from '../lib/ffmpeg/args.ts'
import { SpecError } from '../lib/ffmpeg/names.ts'
import { MAX_SEQUENCE_FRAMES } from '../lib/ffmpeg/sequence.ts'
import type { MediaJobSpec } from '../contracts/api.ts'

/** The `sequence` op: PNG frames to an MP4, one output frame per picture (argv only, no binary run). */

const spec: Extract<MediaJobSpec, { op: 'sequence' }> = { op: 'sequence', frames: ['turn-00.png', 'turn-01.png', 'turn-02.png'], fps: 12, codec: 'h264', quality: 'final', output: 'turntable.mp4' }

test('sequence argv: one input per frame in order, concat, frame n at n/fps, even sides, the preset encode', () => {
  const plan = buildPlan(spec, { dir: '/s/j' })
  deepStrictEqual(plan.args, [
    '-i', '/s/j/turn-00.png', '-i', '/s/j/turn-01.png', '-i', '/s/j/turn-02.png',
    '-filter_complex', '[0:v:0]setsar=1[f0];[1:v:0]setsar=1[f1];[2:v:0]setsar=1[f2];[f0][f1][f2]concat=n=3:v=1:a=0,setpts=N/(12*TB),pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p[out]',
    '-map', '[out]', '-an', '-r', '12', '-frames:v', '3',
    '-c:v', 'libx264', '-crf', '16', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '/s/j/turntable.mp4',
  ])
  deepStrictEqual(plan.outputs, ['turntable.mp4'])
  equal(plan.totalFrames, 3)
  deepStrictEqual(specInputs(spec), ['turn-00.png', 'turn-01.png', 'turn-02.png'])
})

test('sequence with a size: each frame scaled to fit and padded, centred', () => {
  const plan = buildPlan({ ...spec, frames: ['a.png'], size: { width: 640, height: 360 } }, { dir: '/s' })
  const graph = plan.args[plan.args.indexOf('-filter_complex') + 1]
  equal(graph.startsWith('[0:v:0]scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1[f0];'), true)
})

test('sequence specs are checked', () => {
  validateSpec(spec)
  throws(() => validateSpec({ ...spec, frames: [] }), /at least one frame/)
  throws(() => validateSpec({ ...spec, frames: Array.from({ length: MAX_SEQUENCE_FRAMES + 1 }, (_, i) => `f${i}.png`) }), /at most/)
  throws(() => validateSpec({ ...spec, frames: ['a.jpg'] }), /\.png/)
  throws(() => validateSpec({ ...spec, frames: ['../a.png'] }), SpecError)
  throws(() => validateSpec({ ...spec, output: 'a.webm' }), /\.mp4/)
  throws(() => validateSpec({ ...spec, fps: 0 }), /fps/)
  throws(() => validateSpec({ ...spec, size: { width: 0, height: 10 } }), /size/)
  throws(() => validateSpec({ ...spec, codec: 'vp9' as 'h264' }), /codec/)
})

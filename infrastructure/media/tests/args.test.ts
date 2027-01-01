import { test } from 'bun:test'
import { buildPlan, specInputs, validateSpec } from '../lib/ffmpeg/args.ts'
import { AUDIO_CURVES } from '../lib/ffmpeg/assemble.ts'
import { graphEscape } from '../lib/ffmpeg/common.ts'
import { isValidName, SpecError, validateName } from '../lib/ffmpeg/names.ts'
import { videoEncodeArgs } from '../lib/ffmpeg/presets.ts'
import { parseProbe } from '../lib/ffmpeg/probe.ts'
import { ProgressParser } from '../lib/ffmpeg/run.ts'
import { parseAnalysis, tempoSteps } from '../lib/ffmpeg/sound.ts'
import { MEDIA_XFADES, type MediaAudioTrack, type MediaClip, type MediaJobSpec, type MediaProbe } from '../contracts/api.ts'
import { FRAME_LOG, OPEN_SILENCE_LOG, PICTURE_ONLY_LOG, SCENES_LOG, SILENT_LOG } from './analysis-samples.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function equal(actual: unknown, expected: unknown) {
  const a = JSON.stringify(actual)
  const e = JSON.stringify(expected)
  assert(a === e, `expected ${e}\n     got ${a}`)
}
function throws(fn: () => unknown, text: string) {
  try {
    fn()
  } catch (error) {
    assert(error instanceof SpecError && error.message.includes(text), `unexpected error: ${error}`)
    return
  }
  throw new Error(`expected an error containing "${text}"`)
}

const probe = (frames: number, fps = 24): MediaProbe => ({
  durationMs: Math.round(frames / fps * 1000),
  video: { codec: 'h264', width: 640, height: 360, fps, frames, pixelFormat: 'yuv420p' },
  audio: null,
  sizeBytes: 1,
  format: 'mp4',
})
const ctx = { dir: '/s/j' }

test('names reject folders, dots and hidden files', () => {
  for (const bad of ['', 'a/b', '..', 'a..b', '.hidden', '../x', 'a\\b', 'x.part', 'a b']) assert(!isValidName(bad), bad)
  assert(isValidName('clip-1.mp4'))
  throws(() => validateName('a/b'), 'Invalid name')
})

test('presets: h264 quality tiers, faststart, hevc tag', () => {
  equal(videoEncodeArgs('h264', 'final', 'o.mp4'), ['-c:v', 'libx264', '-crf', '16', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart'])
  equal(videoEncodeArgs('h264', 'proxy', 'o.mkv'), ['-c:v', 'libx264', '-crf', '23', '-preset', 'veryfast', '-pix_fmt', 'yuv420p'])
  equal(videoEncodeArgs('h264', 'intermediate', 'o.mp4').slice(0, 6), ['-c:v', 'libx264', '-crf', '8', '-preset', 'medium'])
  assert(videoEncodeArgs('hevc', 'final', 'o.mp4').includes('hvc1'))
  assert(videoEncodeArgs('av1', 'final', 'o.webm').includes('libsvtav1'))
  assert(!videoEncodeArgs('av1', 'final', 'o.webm').includes('+faststart'))
})

test('thumbnail argv', () => {
  const plan = buildPlan({ op: 'thumbnail', input: 'a.mp4', at: 1.5, size: { width: 320, height: 180 }, output: 't.jpg' }, ctx)
  equal(plan.args, ['-ss', '1.5', '-i', '/s/j/a.mp4', '-map', '0:v:0', '-vf', 'scale=320:180:force_original_aspect_ratio=decrease', '-frames:v', '1', '-update', '1', '-q:v', '2', '/s/j/t.jpg'])
  equal(plan.outputs, ['t.jpg'])
  // a still (an uploaded JPEG made a PNG) is never seeked: FFmpeg 7.1 decodes no frame of it at -ss 0
  const still = buildPlan({ op: 'thumbnail', input: 'in.jpg', at: 0, size: { width: 1024, height: 576 }, output: 'out.png' }, ctx)
  equal(still.args.slice(0, 2), ['-i', '/s/j/in.jpg'])
})

test('frames: timestamps give one output each, sheet tiles', () => {
  const plan = buildPlan({ op: 'frames', input: 'a.mp4', at: [0, 2], size: { width: 100, height: 100 }, output: 'f' }, ctx)
  equal(plan.args, [
    '-ss', '0', '-i', '/s/j/a.mp4', '-ss', '2', '-i', '/s/j/a.mp4',
    '-map', '0:v:0', '-vf', 'scale=100:100:force_original_aspect_ratio=decrease', '-frames:v', '1', '/s/j/f-1.png',
    '-map', '1:v:0', '-vf', 'scale=100:100:force_original_aspect_ratio=decrease', '-frames:v', '1', '/s/j/f-2.png',
  ])
  equal(plan.outputs, ['f-1.png', 'f-2.png'])
  const sheet = buildPlan({ op: 'frames', input: 'a.mp4', at: [0, 1, 2], sheet: { columns: 2, label: true }, output: 's' }, { dir: '/s/j', fontFile: '/f/a.ttf' })
  const graph = sheet.args[sheet.args.indexOf('-filter_complex') + 1]
  assert(graph.includes('concat=n=3:v=1:a=0,tile=2x2[sheet]'), graph)
  assert(graph.includes('[1:v:0]trim=end_frame=1,setpts=PTS-STARTPTS,setsar=1'), graph)
  assert(graph.includes("drawtext=fontfile=/f/a.ttf:text='1s'"), graph)
  equal(sheet.outputs, ['s.png'])
  const noFont = buildPlan({ op: 'frames', input: 'a.mp4', at: [0], sheet: { columns: 1, label: true }, output: 's' }, ctx)
  assert(!noFont.args.join(' ').includes('drawtext'))
})

test('frames: every N seconds', () => {
  const plan = buildPlan({ op: 'frames', input: 'a.mp4', at: { every: 2 }, size: { width: 64, height: 64 }, output: 'e' }, ctx)
  equal(plan.args, ['-i', '/s/j/a.mp4', '-vf', 'fps=1/2,scale=64:64:force_original_aspect_ratio=decrease', '-start_number', '1', '/s/j/e-%d.png'])
  equal(plan.collect, { prefix: 'e', ext: 'png' })
  throws(() => buildPlan({ op: 'frames', input: 'a.mp4', at: { every: 1 }, sheet: { columns: 3 }, output: 's' }, ctx), 'duration')
  const sheet = buildPlan({ op: 'frames', input: 'a.mp4', at: { every: 1 }, sheet: { columns: 3 }, output: 's' }, { dir: '/s/j', probes: [probe(240)] })
  equal(sheet.args.slice(0, 4), ['-i', '/s/j/a.mp4', '-vf', 'fps=1/1,setsar=1,tile=3x4'])
})

test('transcode argv and frame total', () => {
  const plan = buildPlan({ op: 'transcode', input: 'a.mp4', fps: 12, size: { width: 640, height: 360 }, codec: 'h264', quality: 'proxy', output: 'p.mp4' }, { dir: '/s/j', probes: [probe(48)] })
  equal(plan.args, [
    '-i', '/s/j/a.mp4', '-map', '0:v:0', '-an', '-vf', 'fps=12,scale=640:360:force_original_aspect_ratio=decrease:force_divisible_by=2',
    '-c:v', 'libx264', '-crf', '23', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '/s/j/p.mp4',
  ])
  equal(plan.totalFrames, 24)
})

test('assemble: frame-exact trims, conform, pad, concat, encode', () => {
  const plan = buildPlan({
    op: 'assemble',
    clips: [{ input: 'a.mp4' }, { input: 'b.mp4', trimStartFrames: 1, trimEndFrames: 2 }],
    fps: 24,
    size: { width: 1280, height: 720 },
    codec: 'h264',
    quality: 'final',
    output: 'out.mp4',
  }, { dir: '/s/j', probes: [probe(48), probe(30)] })
  const tail = 'fps=24,scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p'
  equal(plan.args, [
    '-i', '/s/j/a.mp4', '-i', '/s/j/b.mp4',
    '-filter_complex', `[0:v:0]setpts=PTS-STARTPTS,${tail}[v0];[1:v:0]trim=start_frame=1:end_frame=28,setpts=PTS-STARTPTS,${tail}[v1];[v0][v1]concat=n=2:v=1:a=0[out]`,
    '-map', '[out]', '-an',
    '-c:v', 'libx264', '-crf', '16', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '/s/j/out.mp4',
  ])
  equal(plan.totalFrames, 48 + 27)
  equal(specInputs({ op: 'assemble', clips: [{ input: 'a' }, { input: 'b' }], fps: 1, size: { width: 1, height: 1 }, codec: 'h264', quality: 'final', output: 'o.mp4' }), ['a', 'b'])
})

test('assemble rejects empty tracks, bad names, empty trims', () => {
  const base = { op: 'assemble', clips: [{ input: 'a.mp4' }], fps: 24, size: { width: 64, height: 64 }, codec: 'h264', quality: 'final', output: 'o.mp4' } as MediaJobSpec & { op: 'assemble' }
  throws(() => validateSpec({ ...base, audio: [{ kind: 'music', clips: [] }] }), 'at least one clip')
  throws(() => validateSpec({ ...base, clips: [{ input: '../x.mp4' }] }), 'Invalid')
  throws(() => validateSpec({ ...base, output: 'a/b.mp4' }), 'Invalid')
  throws(() => validateSpec({ ...base, clips: [] }), 'at least one clip')
  throws(() => buildPlan({ ...base, clips: [{ input: 'a.mp4', trimStartFrames: 5, trimEndFrames: 45 }] }, { dir: '/s', probes: [probe(48)] }), 'no frames')
})

const withAudio = (frames: number, fps = 24): MediaProbe => ({ ...probe(frames, fps), audio: { codec: 'aac', channels: 2, sampleRate: 44100, durationMs: null } })
const assembleBase = { op: 'assemble', clips: [{ input: 'a.mp4' }, { input: 'b.mp4' }], fps: 24, size: { width: 64, height: 64 }, codec: 'h264', quality: 'final', output: 'o.mp4' } as MediaJobSpec & { op: 'assemble' }
const graphOf = (plan: { args: string[] }) => plan.args[plan.args.indexOf('-filter_complex') + 1]

test('assemble clipAudio keep: audio clip plus silent clip', () => {
  const plan = buildPlan({ ...assembleBase, clipAudio: 'keep' }, { dir: '/s/j', probes: [withAudio(48), probe(24)] })
  const tail = 'fps=24,tpad=stop_mode=clone:stop=1,trim=end_frame=%K,setpts=PTS-STARTPTS,fps=24,scale=64:64:force_original_aspect_ratio=decrease,pad=64:64:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p'
  equal(graphOf(plan), [
    `[0:v:0]setpts=PTS-STARTPTS,${tail.replace('%K', '48')}[v0]`,
    '[0:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS,apad=whole_len=96000,atrim=end_sample=96000,asetpts=N/SR/TB[a0]',
    `[1:v:0]setpts=PTS-STARTPTS,${tail.replace('%K', '24')}[v1]`,
    'anullsrc=r=48000:cl=stereo:d=1.1,atrim=end_sample=48000,asetpts=N/SR/TB[a1]',
    '[v0][a0][v1][a1]concat=n=2:v=1:a=1[out][aout]',
  ].join(';'))
  const tailArgs = plan.args.slice(plan.args.indexOf('-map'))
  assert(tailArgs.includes('[out]') && tailArgs.includes('[aout]'))
  assert(!tailArgs.includes('-an'))
  equal(tailArgs.slice(-9, -1), ['-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2'])
  equal(plan.totalFrames, 72)
  const webm = buildPlan({ ...assembleBase, codec: 'av1', output: 'o.webm', clipAudio: 'keep' }, { dir: '/s/j', probes: [withAudio(48), probe(24)] })
  assert(webm.args.includes('libopus'))
})

test('assemble clipAudio keep: trim start uses the clip rate', () => {
  const plan = buildPlan({ ...assembleBase, clips: [{ input: 'a.mp4', trimStartFrames: 15 }], clipAudio: 'keep' }, { dir: '/s/j', probes: [withAudio(60, 30)] })
  assert(graphOf(plan).includes('asetpts=PTS-STARTPTS,atrim=start=0.5,asetpts=PTS-STARTPTS,apad=whole_len='), graphOf(plan))
})

test('assemble clipAudio keep: fades only at cuts', () => {
  const clips = [{ input: 'a.mp4' }, { input: 'b.mp4' }, { input: 'c.mp4' }]
  const plan = buildPlan({ ...assembleBase, clips, clipAudio: 'keep', audioFadeMs: 100 }, { dir: '/s/j', probes: [withAudio(48), withAudio(48), withAudio(48)] })
  const audio = graphOf(plan).split(';').filter((part) => part.includes(':a:0]'))
  assert(audio[0].includes('atrim=end_sample=96000,afade=t=out:st=1.9:d=0.1,asetpts') && !audio[0].includes('afade=t=in'), audio[0])
  assert(audio[1].includes('atrim=end_sample=96000,afade=t=in:d=0.1,afade=t=out:st=1.9:d=0.1,asetpts'), audio[1])
  assert(audio[2].includes('atrim=end_sample=96000,afade=t=in:d=0.1,asetpts') && !audio[2].includes('afade=t=out'), audio[2])
})

test('assemble clipAudio: backward compatible', () => {
  const probes = [probe(48), probe(30)]
  const old = buildPlan(assembleBase, { dir: '/s/j', probes })
  equal(buildPlan({ ...assembleBase, clipAudio: 'none' }, { dir: '/s/j', probes }).args, old.args)
  equal(buildPlan({ ...assembleBase, clipAudio: 'keep' }, { dir: '/s/j', probes }).args, old.args)
  assert(old.args.includes('-an') && !graphOf(old).includes('tpad'))
})

test('assemble clipAudio errors', () => {
  throws(() => validateSpec({ ...assembleBase, clipAudio: 'loud' as 'keep' }), 'clipAudio must be')
  throws(() => validateSpec({ ...assembleBase, audioFadeMs: -1 }), 'audioFadeMs')
  throws(() => validateSpec({ ...assembleBase, audioFadeMs: 2001 }), 'audioFadeMs')
  throws(() => buildPlan({ ...assembleBase, clipAudio: 'keep' }, { dir: '/s/j' }), 'clipAudio needs probes')
})

test('progress parser reads blocks split across chunks', () => {
  const parser = new ProgressParser(100)
  equal(parser.feed('frame=5\nout_time_us=250').length, 0)
  const [first] = parser.feed('000\nspeed=1.5x\nprogress=continue\nframe=10\nout_time_ms=500000\nspeed=N/A\nprogress=end\n')
  equal(first, { progress: { frame: 5, totalFrames: 100, outTimeMs: 250, speed: 1.5 }, ended: false })
  const last = parser.feed('')
  equal(last.length, 0)
})

test('progress parser end block', () => {
  const [end] = new ProgressParser().feed('frame=10\nout_time_ms=500000\nspeed=N/A\nprogress=end\n')
  equal(end, { progress: { frame: 10, totalFrames: null, outTimeMs: 500, speed: null }, ended: true })
})

test('ffprobe json to MediaProbe', () => {
  const result = parseProbe({
    streams: [
      { codec_type: 'video', codec_name: 'h264', width: 1920, height: 1080, avg_frame_rate: '30000/1001', nb_frames: '300', pix_fmt: 'yuv420p' },
      { codec_type: 'audio', codec_name: 'aac', channels: 2, sample_rate: '48000' },
    ],
    format: { duration: '10.01', size: '999', format_name: 'mov,mp4' },
  })
  equal(result.durationMs, 10010)
  equal(result.video, { codec: 'h264', width: 1920, height: 1080, fps: 30000 / 1001, frames: 300, pixelFormat: 'yuv420p' })
  equal(result.audio, { codec: 'aac', channels: 2, sampleRate: 48000, durationMs: null })
  equal(parseProbe({ streams: [], format: {} }).video, null)
})

test('normalize: the sound to an EBU R128 target, the picture copied; a silent clip is copied', () => {
  const spec: MediaJobSpec = { op: 'normalize', input: 'in.mp4', loudness: { integrated: -16, truePeak: -1.5 }, output: 'out.mp4' }
  const plan = buildPlan(spec, { dir: '/s/j', probes: [withAudio(48)] })
  equal(plan.args, ['-i', '/s/j/in.mp4', '-map', '0:v:0?', '-map', '0:a:0', '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2', '-c:v', 'copy', '-movflags', '+faststart', '/s/j/out.mp4'])
  equal(plan.totalFrames, 48)
  const silent = buildPlan(spec, { dir: '/s/j', probes: [probe(24)] })
  assert(silent.args.includes('-an') && !silent.args.includes('-af') && silent.args.includes('copy'))
  equal(specInputs(spec), ['in.mp4'])
  throws(() => validateSpec({ ...spec, loudness: { integrated: -50, truePeak: -1 } }), 'loudness')
  throws(() => validateSpec({ ...spec, loudness: { integrated: -16, truePeak: 2 } }), 'loudness')
})

test('assemble loudness: the cut sound is normalized after the concat', () => {
  const plan = buildPlan({ ...assembleBase, clipAudio: 'keep', loudness: { integrated: -16, truePeak: -1.5 } }, { dir: '/s/j', probes: [withAudio(48), probe(24)] })
  assert(graphOf(plan).endsWith('[v0][a0][v1][a1]concat=n=2:v=1:a=1[out][acat];[acat]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[aout]'), graphOf(plan))
  throws(() => validateSpec({ ...assembleBase, loudness: { integrated: -16, truePeak: -20 } }), 'loudness')
})

test('assemble: a dissolve crossfades a continuation over the frames it repeats, picture and sound, with no dip there', () => {
  const plan = buildPlan({
    ...assembleBase, clipAudio: 'keep', audioFadeMs: 30,
    clips: [{ input: 'a.mp4' }, { input: 'b.mp4', transition: 'dissolve', overlapFrames: 22 }, { input: 'c.mp4' }],
  }, { dir: '/s', probes: [withAudio(243), withAudio(243), withAudio(48)] })
  const graph = graphOf(plan)
  // b starts 22 frames before a ends: offset (243 - 22) / 24 s, over 22 / 24 s (seconds to the millisecond, well inside a frame)
  assert(graph.includes('[v0][v1]xfade=transition=fade:duration=0.917:offset=9.208[vj1]'), graph)
  assert(graph.includes('[a0][a1]acrossfade=d=0.917:c1=tri:c2=tri[aj1]'), graph)
  // the cut after it joins plainly, with its dip
  assert(graph.includes('[vj1][v2]concat=n=2:v=1:a=0[out]') && graph.includes('[aj1][a2]concat=n=2:v=0:a=1[aout]'), graph)
  const audioOf = (index: number) => graph.split(';').find((part) => part.endsWith(`[a${index}]`))!
  assert(!audioOf(0).includes('afade=t=out') && !audioOf(1).includes('afade=t=in') && audioOf(1).includes('afade=t=out') && audioOf(2).includes('afade=t=in'), graph)
  equal(plan.totalFrames, 243 + 243 - 22 + 48)
})

test('assemble: a dissolve needs an overlap shorter than both clips, and never opens the film', () => {
  throws(() => validateSpec({ ...assembleBase, clips: [{ input: 'a.mp4', transition: 'dissolve', overlapFrames: 2 }] }), 'nothing to dissolve from')
  throws(() => validateSpec({ ...assembleBase, clips: [{ input: 'a.mp4' }, { input: 'b.mp4', transition: 'dissolve' }] }), 'overlapFrames')
  throws(() => validateSpec({ ...assembleBase, clips: [{ input: 'a.mp4' }, { input: 'b.mp4', overlapFrames: 3 }] }), 'only for a dissolve')
  throws(() => buildPlan({ ...assembleBase, clips: [{ input: 'a.mp4' }, { input: 'b.mp4', transition: 'dissolve', overlapFrames: 30 }] }, { dir: '/s', probes: [probe(24), probe(48)] }), 'longer than a clip')
})

// ---- Assembly: transitions, speed, J and L cuts, tracks, titles, fades, tags and the sound ops

const fileProbe = (ms: number, channels = 2): MediaProbe => ({
  durationMs: ms,
  video: null,
  audio: { codec: 'pcm_s16le', channels, sampleRate: 48000, durationMs: ms },
  sizeBytes: 1,
  format: 'wav',
})
/** The assemble base with more fields (loosely typed, so a test can also give a bad value). */
const film = (extra: Record<string, unknown>) => ({ ...assembleBase, ...extra }) as unknown as MediaJobSpec
const FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'

test('assemble: xfade takes any FFmpeg transition, a dip goes through black or white, each join with its sound', () => {
  const clips: MediaClip[] = [
    { input: 'a.mp4' },
    { input: 'b.mp4', transition: 'xfade', xfade: 'wipeleft', overlapFrames: 12, audioCurve: 'qsin' },
    { input: 'c.mp4', transition: 'dip', dipColor: 'white', overlapFrames: 6, audioCurve: 'hsin' },
    { input: 'd.mp4' },
  ]
  const plan = buildPlan(film({ clips, clipAudio: 'keep' }), { dir: '/s/j', probes: [withAudio(48), withAudio(72), withAudio(48), withAudio(24)] })
  const graph = graphOf(plan)
  // a|b: the picture wipes over the 12 frames the clips share (b starts 12 before a ends) and the sound crossfades on its curve
  assert(graph.includes('[v0][v1]xfade=transition=wipeleft:duration=0.5:offset=1.5[vj1]'), graph)
  assert(graph.includes('[a0][a1]acrossfade=d=0.5:c1=qsin:c2=qsin[aj1]'), graph)
  // b|c: a dip through white over 6 frames, after the 108 so far; its sound cuts at the middle of the overlap (3 frames off the end
  // of b and the start of c) with a fade out and a fade in of those 3 frames
  assert(graph.includes('[vj1][v2]xfade=transition=fadewhite:duration=0.25:offset=4.25[vj2]'), graph)
  assert(graph.includes('apad=whole_len=138000,atrim=end_sample=138000,afade=t=out:st=2.75:d=0.125:curve=hsin,asetpts=N/SR/TB[a1]'), graph)
  assert(graph.includes('atrim=start=0.125,asetpts=PTS-STARTPTS,apad=whole_len=90000,atrim=end_sample=90000,afade=t=in:d=0.125:curve=hsin,asetpts=N/SR/TB[a2]'), graph)
  assert(graph.includes('[aj1][a2]concat=n=2:v=0:a=1[aj2]'), graph)
  // c|d is a cut after a blend
  assert(graph.includes('[vj2][v3]concat=n=2:v=1:a=0[out]') && graph.includes('[aj2][a3]concat=n=2:v=0:a=1[aout]'), graph)
  equal(plan.totalFrames, 48 + 72 - 12 + 48 - 6 + 24)

  // a dip is through black unless it says white; a dissolve is the plain `fade`, its sound on the curve asked
  const black = buildPlan(film({ clips: [{ input: 'a.mp4' }, { input: 'b.mp4', transition: 'dip', overlapFrames: 4 }] }), { dir: '/s/j', probes: [probe(48), probe(72)] })
  assert(graphOf(black).includes('xfade=transition=fadeblack:duration=0.167:offset=1.833'), graphOf(black))
  const dissolve = buildPlan(film({ clips: [{ input: 'a.mp4' }, { input: 'b.mp4', transition: 'dissolve', overlapFrames: 12, audioCurve: 'esin' }], clipAudio: 'keep' }), { dir: '/s/j', probes: [withAudio(48), withAudio(72)] })
  assert(graphOf(dissolve).includes('xfade=transition=fade:duration=0.5:offset=1.5') && graphOf(dissolve).includes('acrossfade=d=0.5:c1=esin:c2=esin'), graphOf(dissolve))
  // every name the contract lists and every FFmpeg curve passes the validation
  for (const name of MEDIA_XFADES) validateSpec(film({ clips: [{ input: 'a.mp4' }, { input: 'b.mp4', transition: 'xfade', xfade: name, overlapFrames: 3 }] }))
  equal(AUDIO_CURVES.length, 24)
  for (const curve of AUDIO_CURVES) validateSpec(film({ clips: [{ input: 'a.mp4' }, { input: 'b.mp4', transition: 'dissolve', overlapFrames: 3, audioCurve: curve }] }))
})

test('assemble: a cut before a blend gives xfade the clip time base back (concat leaves 1/1000000)', () => {
  const plan = buildPlan(film({ clips: [{ input: 'a.mp4' }, { input: 'b.mp4' }, { input: 'c.mp4', transition: 'xfade', xfade: 'fade', overlapFrames: 4 }] }), { dir: '/s/j', probes: [probe(48), probe(72), probe(48)] })
  const graph = graphOf(plan)
  assert(graph.includes('[v0][v1]concat=n=2:v=1:a=0,fps=24[vj1];[vj1][v2]xfade=transition=fade:duration=0.167:offset=4.833[out]'), graph)
  equal(plan.totalFrames, 48 + 72 + 48 - 4)
})

test('assemble: transition fields are validated', () => {
  const join = (clip: Record<string, unknown>) => film({ clips: [{ input: 'a.mp4' }, { input: 'b.mp4', ...clip }] })
  throws(() => validateSpec(join({ transition: 'wipe' })), 'transition must be')
  throws(() => validateSpec(join({ transition: 'xfade', overlapFrames: 3 })), 'xfade must be one of')
  throws(() => validateSpec(join({ transition: 'xfade', xfade: 'spin', overlapFrames: 3 })), 'xfade must be one of')
  throws(() => validateSpec(join({ transition: 'dissolve', xfade: 'fade', overlapFrames: 3 })), 'only for transition "xfade"')
  throws(() => validateSpec(join({ transition: 'dip', dipColor: 'red', overlapFrames: 3 })), 'dipColor must be')
  throws(() => validateSpec(join({ transition: 'dissolve', dipColor: 'white', overlapFrames: 3 })), 'only for transition "dip"')
  throws(() => validateSpec(join({ transition: 'dip' })), 'A dip needs overlapFrames')
  throws(() => validateSpec(join({ overlapFrames: 3 })), 'only for a dissolve, xfade or dip')
  throws(() => validateSpec(join({ audioCurve: 'tri' })), 'audioCurve is only for')
  throws(() => validateSpec(join({ transition: 'dip', overlapFrames: 3, audioCurve: 'wobble' })), 'audioCurve must be one of')
  throws(() => validateSpec(film({ clips: [{ input: 'a.mp4', transition: 'xfade', xfade: 'fade', overlapFrames: 2 }] })), 'nothing to xfade from')
  throws(() => buildPlan(join({ transition: 'dip', overlapFrames: 30 }), { dir: '/s', probes: [probe(24), probe(48)] }), 'dip into')
})

test('assemble: speed changes the picture time and the sound tempo, and the output frames follow', () => {
  const plan = buildPlan(film({ clipAudio: 'keep', clips: [{ input: 'a.mp4', speed: 2 }, { input: 'b.mp4', speed: 0.3, trimStartFrames: 12 }] }), { dir: '/s/j', probes: [withAudio(48), withAudio(72)] })
  const graph = graphOf(plan)
  // 48 frames at 2x are 24 frames; the 60 frames from frame 12 at 0.3x are 200
  assert(graph.includes('[0:v:0]setpts=PTS-STARTPTS,setpts=PTS/2,fps=24,tpad=stop_mode=clone:stop=1,trim=end_frame=24,'), graph)
  assert(graph.includes('trim=start_frame=12,setpts=PTS-STARTPTS,setpts=PTS/0.3,fps=24,tpad=stop_mode=clone:stop=1,trim=end_frame=200,'), graph)
  // the sound's tempo steps stay within atempo's 0.5 to 2, and the segment is pinned back to 48 kHz before its length is fixed
  const pinned = 'aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo'
  assert(graph.includes(`asetpts=PTS-STARTPTS,atempo=2,asetpts=PTS-STARTPTS,${pinned},apad=whole_len=48000,atrim=end_sample=48000,asetpts=N/SR/TB[a0]`), graph)
  assert(graph.includes(`atrim=start=0.5,asetpts=PTS-STARTPTS,atempo=0.5,atempo=0.6,asetpts=PTS-STARTPTS,${pinned},apad=whole_len=400000,atrim=end_sample=400000,asetpts=N/SR/TB[a1]`), graph)
  equal(plan.totalFrames, 24 + 200)
  // a silent film changes only its picture
  const silent = buildPlan(film({ clips: [{ input: 'a.mp4', speed: 0.5 }] }), { dir: '/s/j', probes: [probe(48)] })
  assert(graphOf(silent).includes('setpts=PTS/0.5,fps=24') && !graphOf(silent).includes('atempo'), graphOf(silent))
  equal(silent.totalFrames, 96)
  equal(tempoSteps(4), ['atempo=2', 'atempo=2'])
  equal(tempoSteps(0.25), ['atempo=0.5', 'atempo=0.5'])
  equal(tempoSteps(3), ['atempo=2', 'atempo=1.5'])
  equal(tempoSteps(0.3), ['atempo=0.5', 'atempo=0.6'])
  equal(tempoSteps(2), ['atempo=2'])
  equal(tempoSteps(0.75), ['atempo=0.75'])
  for (const speed of [0.2, 4.5, '2']) throws(() => validateSpec(film({ clips: [{ input: 'a.mp4', speed }] })), 'speed must be a number from 0.25 to 4')
})

test('assemble: freezeEndFrames holds the last frame, and the held sound is silent', () => {
  const plan = buildPlan(film({ clipAudio: 'keep', clips: [{ input: 'a.mp4', freezeEndFrames: 24 }, { input: 'b.mp4' }] }), { dir: '/s/j', probes: [withAudio(48), withAudio(72)] })
  const graph = graphOf(plan)
  // 48 played frames and 24 held (and a spare to trim off); 2 s of sound, then silence for the hold
  assert(graph.includes('[0:v:0]setpts=PTS-STARTPTS,fps=24,tpad=stop_mode=clone:stop=25,trim=end_frame=72,'), graph)
  assert(graph.includes('apad=whole_len=96000,atrim=end_sample=96000,apad=whole_len=144000,asetpts=N/SR/TB[a0]'), graph)
  equal(plan.totalFrames, 48 + 24 + 72)
  // a silent film holds the picture only
  const silent = buildPlan(film({ clips: [{ input: 'a.mp4', freezeEndFrames: 5 }, { input: 'b.mp4' }] }), { dir: '/s/j', probes: [probe(48), probe(72)] })
  assert(graphOf(silent).startsWith('[0:v:0]setpts=PTS-STARTPTS,fps=24,tpad=stop_mode=clone:stop=6,trim=end_frame=53,'), graphOf(silent))
  equal(silent.totalFrames, 125)
  // a clip with no sound is silent for all of its frames, hold included
  const bare = buildPlan(film({ clipAudio: 'keep', clips: [{ input: 'a.mp4' }, { input: 'c.mp4', freezeEndFrames: 12 }] }), { dir: '/s/j', probes: [withAudio(48), probe(24)] })
  assert(graphOf(bare).includes('anullsrc=r=48000:cl=stereo:d=1.6,atrim=end_sample=72000,asetpts=N/SR/TB[a1]'), graphOf(bare))
  for (const frames of [-1, 1.5, 100001]) throws(() => validateSpec(film({ clips: [{ input: 'a.mp4', freezeEndFrames: frames }] })), 'freezeEndFrames must be an integer from 0 to 100000')
})

test('assemble: gainDb is the volume of the clip\'s own sound', () => {
  const plan = buildPlan(film({ clipAudio: 'keep', clips: [{ input: 'a.mp4', gainDb: -6 }, { input: 'b.mp4', gainDb: 3.5 }] }), { dir: '/s/j', probes: [withAudio(48), withAudio(72)] })
  const graph = graphOf(plan)
  assert(graph.includes('asetpts=PTS-STARTPTS,volume=-6dB,apad=whole_len=96000'), graph)
  assert(graph.includes('asetpts=PTS-STARTPTS,volume=3.5dB,apad=whole_len=144000'), graph)
  // there is no sound to gain in a silent film, and the old graph is unchanged
  const silent = buildPlan(film({ clips: [{ input: 'a.mp4', gainDb: -6 }, { input: 'b.mp4' }] }), { dir: '/s/j', probes: [withAudio(48), withAudio(72)] })
  assert(!graphOf(silent).includes('volume'), graphOf(silent))
  for (const gain of [-61, 25, '3']) throws(() => validateSpec(film({ clips: [{ input: 'a.mp4', gainDb: gain }] })), 'gainDb must be a number from -60 to 24')
})

test('assemble: J and L cuts move a clip\'s sound against its picture, within the clips beside it and the film', () => {
  // b's sound starts 12 frames before its picture (a J cut): the whole of its own sound (3 s from the source's 1 s, where its
  // picture starts) placed 1.5 s into the film, faded at its edges; its slot in the joined sound is silence
  const plan = buildPlan(film({ clipAudio: 'keep', audioFadeMs: 20, clips: [{ input: 'a.mp4' }, { input: 'b.mp4', trimStartFrames: 24, audioOffsetFrames: -12 }] }), { dir: '/s/j', probes: [withAudio(48), withAudio(96)] })
  const graph = graphOf(plan)
  assert(graph.includes('[0:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS,apad=whole_len=96000,atrim=end_sample=96000,afade=t=out:st=1.98:d=0.02,asetpts=N/SR/TB[a0]'), graph)
  assert(graph.includes('anullsrc=r=48000:cl=stereo:d=3.1,atrim=end_sample=144000,asetpts=N/SR/TB[a1]'), graph)
  assert(graph.includes('[1:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS,atrim=start=1,asetpts=PTS-STARTPTS,apad=whole_len=144000,atrim=end_sample=144000,afade=t=in:d=0.02,afade=t=out:st=2.98:d=0.02,adelay=1500:all=1,asetpts=N/SR/TB[s1]'), graph)
  // the picture is joined as before, the moved sound is summed with the joined sound (the first input sets the film's length)
  assert(graph.includes('[v0][a0][v1][a1]concat=n=2:v=1:a=1[out][acat]'), graph)
  assert(graph.endsWith('[acat][s1]amix=inputs=2:normalize=0:duration=first,asetpts=N/SR/TB[aout]'), graph)
  equal(plan.totalFrames, 48 + 72)

  // an L cut: a's sound starts 24 frames after its picture and runs on over the next clip (which has no sound of its own)
  const lag = buildPlan(film({ clipAudio: 'keep', clips: [{ input: 'a.mp4', audioOffsetFrames: 24 }, { input: 'c.mp4' }] }), { dir: '/s/j', probes: [withAudio(48), probe(48)] })
  assert(graphOf(lag).includes('asetpts=PTS-STARTPTS,apad=whole_len=96000,atrim=end_sample=96000,adelay=1000:all=1,asetpts=N/SR/TB[s0]'), graphOf(lag))
  assert(graphOf(lag).endsWith('[acat][s0]amix=inputs=2:normalize=0:duration=first,asetpts=N/SR/TB[aout]'), graphOf(lag))
  equal(lag.totalFrames, 96)

  // a sound moved past the clips beside its own is cut there (b's 72 frames from frame 108 end with c, which ends at frame 150)
  const reach = buildPlan(film({ clipAudio: 'keep', clips: [{ input: 'a.mp4' }, { input: 'b.mp4', audioOffsetFrames: 60 }, { input: 'c.mp4' }, { input: 'd.mp4' }] }), { dir: '/s/j', probes: [withAudio(48), withAudio(72), withAudio(30), withAudio(48)] })
  assert(graphOf(reach).includes('atrim=end_sample=144000,atrim=start=0:end=1.75,asetpts=PTS-STARTPTS,adelay=4500:all=1,asetpts=N/SR/TB[s1]'), graphOf(reach))
  // one moved out of the film altogether leaves nothing to mix
  const gone = buildPlan(film({ clipAudio: 'keep', clips: [{ input: 'a.mp4' }, { input: 'b.mp4', audioOffsetFrames: -200 }] }), { dir: '/s/j', probes: [withAudio(48), withAudio(72)] })
  assert(graphOf(gone).endsWith('[acat]asetpts=N/SR/TB[aout]') && !graphOf(gone).includes('amix'), graphOf(gone))
  // a clip with no sound has nothing to move, and a silent film no sound at all
  const bare = buildPlan(film({ clipAudio: 'keep', clips: [{ input: 'a.mp4' }, { input: 'c.mp4', audioOffsetFrames: 12 }] }), { dir: '/s/j', probes: [withAudio(48), probe(24)] })
  assert(graphOf(bare).endsWith('[v0][a0][v1][a1]concat=n=2:v=1:a=1[out][aout]'), graphOf(bare))
  const silent = buildPlan(film({ clips: [{ input: 'a.mp4' }, { input: 'b.mp4', audioOffsetFrames: -12 }] }), { dir: '/s/j', probes: [probe(48), probe(72)] })
  assert(graphOf(silent).endsWith('[v0][v1]concat=n=2:v=1:a=0[out]'), graphOf(silent))
})

test('assemble: a moved sound goes with a blend, the loudness and the ducking tracks, and the offsets are whole frames', () => {
  // b dissolves in at frame 36; its sound, 6 frames early, is placed at frame 30
  const dissolve = buildPlan(film({
    clipAudio: 'keep', loudness: { integrated: -16, truePeak: -1.5 },
    clips: [{ input: 'a.mp4' }, { input: 'b.mp4', transition: 'dissolve', overlapFrames: 12, audioOffsetFrames: -6 }],
  }), { dir: '/s/j', probes: [withAudio(48), withAudio(72)] })
  const graph = graphOf(dissolve)
  assert(graph.includes('[a0][a1]acrossfade=d=0.5:c1=tri:c2=tri[acat]'), graph)
  assert(graph.includes('apad=whole_len=144000,atrim=end_sample=144000,adelay=1250:all=1,asetpts=N/SR/TB[s1]'), graph)
  assert(graph.endsWith('[acat][s1]amix=inputs=2:normalize=0:duration=first,asetpts=N/SR/TB[ashift];[ashift]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[aout]'), graph)
  // the sound a ducking track listens to includes it
  const duck = buildPlan(film({
    clipAudio: 'keep',
    clips: [{ input: 'a.mp4' }, { input: 'b.mp4', audioOffsetFrames: 12 }],
    audio: [{ kind: 'music', duck: { amountDb: 10 }, clips: [{ input: 'm.wav', startMs: 0 }] }],
  }), { dir: '/s/j', probes: [withAudio(48), withAudio(72), fileProbe(6000)] })
  assert(graphOf(duck).includes('[acat][s1]amix=inputs=2:normalize=0:duration=first,asetpts=N/SR/TB[ashift];[ashift]asplit=2[amain][key0]'), graphOf(duck))
  for (const offset of [1.5, 100001, -100001, '3']) throws(() => validateSpec(film({ clips: [{ input: 'a.mp4', audioOffsetFrames: offset }] })), 'audioOffsetFrames must be an integer from -100000 to 100000')
  // zero is no offset, on any clip
  validateSpec(film({ clips: [{ input: 'a.mp4', audioOffsetFrames: 0 }, { input: 'b.mp4', transition: 'dissolve', overlapFrames: 3, audioOffsetFrames: 0 }] }))
  // a dissolve still needs more sound than it overlaps once the next join's dip has taken its half (b keeps 72 - 35 = 37 frames of 40)
  throws(() => buildPlan(film({
    clipAudio: 'keep',
    clips: [{ input: 'a.mp4' }, { input: 'b.mp4', transition: 'dissolve', overlapFrames: 40 }, { input: 'c.mp4', transition: 'dip', overlapFrames: 70 }],
  }), { dir: '/s', probes: [withAudio(48), withAudio(72), withAudio(72)] }), 'less sound than the dissolve')
})

test('assemble: tracks are cut, delayed, gained, ducked under the clips and mixed, the film\'s loudness after', () => {
  const tracks: MediaAudioTrack[] = [
    { kind: 'music', gainDb: -6, duck: { amountDb: 12 }, clips: [{ input: 'm.wav', startMs: 500, inMs: 1000, outMs: 4000, gainDb: -3, fadeInMs: 300, fadeOutMs: 500 }] },
    { kind: 'effects', clips: [{ input: 'e1.wav', startMs: 1000 }, { input: 'e2.wav', startMs: 2000, inMs: 100 }] },
  ]
  const probes = [withAudio(48), withAudio(72), fileProbe(6000), fileProbe(1500, 1), fileProbe(2500, 1)]
  const plan = buildPlan(film({ clipAudio: 'keep', audio: tracks, loudness: { integrated: -16, truePeak: -1.5 } }), { dir: '/s/j', probes })
  const graph = graphOf(plan)
  const stereo = 'aformat=sample_fmts=fltp:channel_layouts=stereo'
  const pinned = 'aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo'
  // the clips' inputs come first, then each track clip's, in order
  equal(plan.args.slice(0, 10), ['-i', '/s/j/a.mp4', '-i', '/s/j/b.mp4', '-i', '/s/j/m.wav', '-i', '/s/j/e1.wav', '-i', '/s/j/e2.wav'])
  assert(graph.includes('[v0][a0][v1][a1]concat=n=2:v=1:a=1[out][acat]'), graph)
  // the clips' sound is split for the one track that ducks
  assert(graph.includes('[acat]asplit=2[amain][key0]'), graph)
  // a piece: the 1 s to 4 s of the file, gained, faded in and out (2.5 s into its 3 s), delayed 0.5 s (500 ms)
  assert(graph.includes(`[2:a:0]aresample=48000,${stereo},asetpts=PTS-STARTPTS,atrim=start=1:end=4,asetpts=PTS-STARTPTS,volume=-3dB,afade=t=in:d=0.3,afade=t=out:st=2.5:d=0.5,adelay=500:all=1[t0c0]`), graph)
  // the track: its gain, padded and cut to the film (5 s, 240000 samples)
  assert(graph.includes(`[t0c0]volume=-6dB,${pinned},apad=whole_len=240000,atrim=end_sample=240000,asetpts=N/SR/TB[t0]`), graph)
  // ducked 12 dB: ratio 7 and the threshold that drops it that much under dialogue
  assert(graph.includes('[t0][key0]sidechaincompress=threshold=0.0316:ratio=7:attack=20:release=400:makeup=1[t0d]'), graph)
  // two pieces on one track are mixed with amix at their own levels
  assert(graph.includes(`[3:a:0]aresample=48000,${stereo},asetpts=PTS-STARTPTS,adelay=1000:all=1[t1c0]`), graph)
  assert(graph.includes(`[4:a:0]aresample=48000,${stereo},asetpts=PTS-STARTPTS,atrim=start=0.1,asetpts=PTS-STARTPTS,adelay=2000:all=1[t1c1]`), graph)
  assert(graph.includes(`[t1c0][t1c1]amix=inputs=2:normalize=0:duration=longest,${pinned},apad=whole_len=240000,atrim=end_sample=240000,asetpts=N/SR/TB[t1]`), graph)
  // the clips' sound and the tracks are summed at the spec's levels, and the film's loudness is applied to the sum
  assert(graph.endsWith('[amain][t0d][t1]amix=inputs=3:normalize=0:duration=first,asetpts=N/SR/TB[amix];[amix]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[aout]'), graph)
  equal(plan.args.slice(-11), ['-map', '[aout]', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2', '/s/j/o.mp4'])

  // a film with no clip sound is mixed from the tracks alone (and not silent: no -an)
  const only = buildPlan(film({ audio: [{ kind: 'music', clips: [{ input: 'm.wav', startMs: 0 }] }] }), { dir: '/s/j', probes: [probe(48), probe(72), fileProbe(6000)] })
  assert(graphOf(only).endsWith('[2:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[t0c0];[t0c0]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,apad=whole_len=240000,atrim=end_sample=240000,asetpts=N/SR/TB[t0];[t0]asetpts=N/SR/TB[aout]'), graphOf(only))
  assert(only.args.includes('[aout]') && !only.args.includes('-an'))
  // a track that ducks plays whole when no clip has sound to listen to
  const deaf = buildPlan(film({ clipAudio: 'keep', audio: [{ kind: 'music', duck: { amountDb: 10 }, clips: [{ input: 'm.wav', startMs: 0 }] }] }), { dir: '/s/j', probes: [probe(48), probe(72), fileProbe(6000)] })
  assert(!graphOf(deaf).includes('sidechaincompress') && !graphOf(deaf).includes('asplit'), graphOf(deaf))
  equal(specInputs(film({ clips: [{ input: 'a.mp4' }, { input: 'b.mp4' }], audio: tracks })), ['a.mp4', 'b.mp4', 'm.wav', 'e1.wav', 'e2.wav'])
})

test('assemble: tracks are validated', () => {
  const track = (extra: Record<string, unknown>, clip: Record<string, unknown> = {}) => film({ clipAudio: 'keep', audio: [{ kind: 'music', clips: [{ input: 'm.wav', startMs: 0, ...clip }], ...extra }] })
  validateSpec(track({}))
  throws(() => validateSpec(track({ kind: 'jingle' })), 'kind must be')
  throws(() => validateSpec(film({ audio: [{ kind: 'music', clips: [] }] })), 'at least one clip')
  throws(() => validateSpec(film({ audio: 'music' })), 'up to 16 tracks')
  throws(() => validateSpec(track({}, { input: '../m.wav' })), 'Invalid')
  throws(() => validateSpec(track({}, { startMs: -1 })), 'startMs must be a number from 0')
  throws(() => validateSpec(track({}, { inMs: 500, outMs: 500 })), 'outMs must be after inMs')
  throws(() => validateSpec(track({}, { outMs: 1000, fadeInMs: 600, fadeOutMs: 600 })), 'fades are longer than the piece')
  throws(() => validateSpec(track({}, { gainDb: 30 })), 'clip gainDb must be a number from -60 to 24')
  throws(() => validateSpec(track({ gainDb: -70 })), 'gainDb must be a number from -60 to 24')
  throws(() => validateSpec(track({ duck: { amountDb: 41 } })), 'duck amountDb must be a number from 0 to 40')
  throws(() => validateSpec(film({ audio: [{ kind: 'music', duck: { amountDb: 6 }, clips: [{ input: 'm.wav', startMs: 0 }] }] })), 'set clipAudio to "keep"')
  // what only the probes show: an input with no sound
  throws(() => buildPlan(track({}), { dir: '/s', probes: [withAudio(48), withAudio(72), probe(24)] }), '"m.wav" has no sound for an audio track')
  // the tracks need the film's length, which only the probes give
  throws(() => buildPlan(film({ audio: [{ kind: 'music', clips: [{ input: 'm.wav', startMs: 0 }] }] }), { dir: '/s' }), 'need every clip length')
})

test('assemble: titles are drawn with the service font, escaped for the graph, placed and faded by alpha', () => {
  const plan = buildPlan(film({
    titles: [
      { text: 'It\'s: [a], b=c; 100%', startMs: 0, endMs: 2000, position: 'center', size: 48, color: '#FFFFFF', fadeMs: 300 },
      { text: 'Lower\nthird', startMs: 1000, endMs: 2500, position: 'lower-third', size: 36, color: 'yellow' },
      { text: 'Top', startMs: 0, endMs: 1000, position: 'top', size: 24, color: '#ff8800cc' },
    ],
    fadeInFrames: 12, fadeOutFrames: 24,
  }), { dir: '/s/j', probes: [probe(48), probe(72)], fontFile: FONT })
  const graph = graphOf(plan)
  const shadow = (n: number) => `shadowx=${n}:shadowy=${n}:shadowcolor=0x000000@0.6`
  const font = `drawtext=fontfile=${FONT}`
  assert(graph.includes('[v0][v1]concat=n=2:v=1:a=0[vcut];[vcut]drawtext='), graph)
  // the text is escaped once for the filter's options and again for the graph; `expansion=none` keeps % and \ literal
  assert(graph.includes(`${font}:text=${String.raw`It\\\'s\\: \[a\]\, b\=c\; 100%`}:expansion=none:fontsize=48:fontcolor=0xffffff:x=(w-text_w)/2:y=(h-text_h)/2:${shadow(2)}:alpha='if(lt(t,0.3),(t-0)/0.3,if(lt(t,1.7),1,(2-t)/0.3))':enable='between(t,0,2)',`), graph)
  // a lower third has a box, a line break stays one, and no fade means no alpha
  assert(graph.includes(`${font}:text=Lower\nthird:expansion=none:fontsize=36:fontcolor=yellow:x=w*0.07:y=h-text_h-h*0.12:box=1:boxcolor=0x000000@0.55:boxborderw=14:${shadow(2)}:enable='between(t,1,2.5)',`), graph)
  assert(graph.includes(`${font}:text=Top:expansion=none:fontsize=24:fontcolor=0xff8800cc:x=(w-text_w)/2:y=h*0.08:${shadow(1)}:enable='between(t,0,1)'[vtitle]`), graph)
  assert(graph.endsWith('[vtitle]fade=t=in:s=0:n=12,fade=t=out:s=96:n=24[out]'), graph)
  equal(graphEscape('a:b'), String.raw`a\\:b`)
  equal(graphEscape(String.raw`C:\Fonts\x.ttf`), String.raw`C\\:\\\\Fonts\\\\x.ttf`)

  const text = { text: 'Hello', startMs: 0, endMs: 1000, position: 'center', size: 24, color: 'white' }
  const titled = (extra: Record<string, unknown>) => film({ titles: [{ ...text, ...extra }] })
  validateSpec(titled({}))
  throws(() => buildPlan(titled({}), { dir: '/s/j', probes: [probe(48), probe(72)] }), 'Titles need a font')
  throws(() => validateSpec(titled({ text: '  ' })), 'text must be 1 to 500 characters')
  throws(() => validateSpec(titled({ text: 'a'.repeat(501) })), 'text must be 1 to 500 characters')
  throws(() => validateSpec(titled({ text: 'a\u0007b' })), 'control character')
  throws(() => validateSpec(titled({ text: 'a\rb' })), 'control character')
  throws(() => validateSpec(titled({ position: 'middle' })), 'position must be')
  throws(() => validateSpec(titled({ color: 'rgb(1,2,3)' })), 'color must be a hex colour')
  throws(() => validateSpec(titled({ color: '#12345' })), 'color must be a hex colour')
  throws(() => validateSpec(titled({ size: 7 })), 'size must be a number from 8 to 600')
  throws(() => validateSpec(titled({ endMs: 0 })), 'endMs must be after startMs')
  throws(() => validateSpec(titled({ fadeMs: 600 })), 'fades are longer than the title')
  throws(() => validateSpec(film({ titles: Array.from({ length: 65 }, () => text) })), 'up to 64 titles')
})

test('assemble: fades at both ends, a crf override and tags written into the file', () => {
  const faded = buildPlan(film({ clipAudio: 'keep', loudness: { integrated: -16, truePeak: -1.5 }, fadeInFrames: 12, fadeOutFrames: 24 }), { dir: '/s/j', probes: [withAudio(48), withAudio(72)] })
  const graph = graphOf(faded)
  // the sound is levelled, then faded (so the fades reach silence); picture and sound fade over the same frames
  assert(graph.includes('[v0][a0][v1][a1]concat=n=2:v=1:a=1[vcut][acat];[acat]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[aloud];[aloud]afade=t=in:st=0:d=0.5,afade=t=out:st=4:d=1[aout];[vcut]fade=t=in:s=0:n=12,fade=t=out:s=96:n=24[out]'), graph)
  const out = buildPlan(film({ fadeOutFrames: 6 }), { dir: '/s/j', probes: [probe(48), probe(72)] })
  assert(graphOf(out).endsWith('[vcut]fade=t=out:s=114:n=6[out]') && !graphOf(out).includes('fade=t=in'), graphOf(out))
  throws(() => buildPlan(film({ fadeInFrames: 100, fadeOutFrames: 100 }), { dir: '/s', probes: [probe(48), probe(72)] }), 'longer than the film')
  throws(() => validateSpec(film({ fadeInFrames: -1 })), 'fadeInFrames must be an integer from 0')
  throws(() => validateSpec(film({ fadeOutFrames: 1.5 })), 'fadeOutFrames must be an integer from 0')

  // crf replaces the preset's; a tag outside the ones mp4 keeps needs use_metadata_tags, and the first input's own tags are dropped
  const tagged = buildPlan(film({ crf: 30, metadata: { title: 'My cut', comment: 'Made with MiniMax H3', aistudio_cut: 'c1' } }), { dir: '/s/j', probes: [probe(48), probe(72)] })
  equal(tagged.args.slice(tagged.args.indexOf('-map')), [
    '-map', '[out]', '-an',
    '-c:v', 'libx264', '-crf', '30', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart+use_metadata_tags',
    '-map_metadata', '-1', '-metadata', 'title=My cut', '-metadata', 'comment=Made with MiniMax H3', '-metadata', 'aistudio_cut=c1',
    '/s/j/o.mp4',
  ])
  const standard = buildPlan(film({ metadata: { title: 'x', description: 'y' } }), { dir: '/s/j', probes: [probe(48), probe(72)] })
  assert(standard.args.includes('+faststart') && !standard.args.includes('+faststart+use_metadata_tags'))
  equal(videoEncodeArgs('hevc', 'final', 'o.mp4', { crf: 20 }).slice(0, 6), ['-c:v', 'libx265', '-crf', '20', '-preset', 'slow'])
  equal(videoEncodeArgs('av1', 'proxy', 'o.webm', { crf: 63 }).slice(0, 4), ['-c:v', 'libsvtav1', '-crf', '63'])
  equal(videoEncodeArgs('h264', 'final', 'o.mp4'), ['-c:v', 'libx264', '-crf', '16', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart'])
  throws(() => validateSpec(film({ crf: 52 })), 'crf must be an integer from 0 to 51 for h264')
  throws(() => validateSpec(film({ crf: 1.5 })), 'crf must be an integer')
  validateSpec(film({ codec: 'av1', output: 'o.webm', crf: 63 }))
  throws(() => validateSpec(film({ metadata: { '1abc': 'x' } })), 'Invalid metadata key')
  throws(() => validateSpec(film({ metadata: { 'a b': 'x' } })), 'Invalid metadata key')
  throws(() => validateSpec(film({ metadata: { ['k'.repeat(65)]: 'x' } })), 'Invalid metadata key')
  throws(() => validateSpec(film({ metadata: { title: 'x'.repeat(4001) } })), 'must be text of up to 4000 characters')
  throws(() => validateSpec(film({ metadata: { title: 5 } })), 'must be text of up to 4000 characters')
  throws(() => validateSpec(film({ metadata: ['title'] })), 'up to 32 tags')
  throws(() => validateSpec(film({ metadata: Object.fromEntries(Array.from({ length: 33 }, (_, i) => [`k${i}`, 'v'])) })), 'up to 32 tags')
})

test('analyze: ebur128, silencedetect and scdet in one pass to the null muxer', () => {
  const both = buildPlan({ op: 'analyze', input: 'a.mp4' }, { dir: '/s/j', probes: [withAudio(48)] })
  equal(both.args, [
    '-i', '/s/j/a.mp4',
    '-filter_complex', '[0:a:0]ebur128=peak=true:framelog=quiet,silencedetect=noise=-45dB:duration=0.4[a];[0:v:0]scdet=threshold=10[v]',
    '-map', '[a]', '-map', '[v]', '-f', 'null', '-',
  ])
  equal(both.outputs, [])
  equal(both.totalFrames, 48)
  const custom = buildPlan({ op: 'analyze', input: 'a.mp4', silenceDb: -30, silenceMs: 250, sceneThreshold: 25 }, { dir: '/s/j', probes: [withAudio(48)] })
  assert(graphOf(custom) === '[0:a:0]ebur128=peak=true:framelog=quiet,silencedetect=noise=-30dB:duration=0.25[a];[0:v:0]scdet=threshold=25[v]', graphOf(custom))
  // a sound file has no scene changes, a picture no loudness, and nothing to read is refused
  assert(graphOf(buildPlan({ op: 'analyze', input: 'm.wav' }, { dir: '/s/j', probes: [fileProbe(2000)] })) === '[0:a:0]ebur128=peak=true:framelog=quiet,silencedetect=noise=-45dB:duration=0.4[a]')
  assert(graphOf(buildPlan({ op: 'analyze', input: 'c.mp4' }, { dir: '/s/j', probes: [probe(24)] })) === '[0:v:0]scdet=threshold=10[v]')
  throws(() => buildPlan({ op: 'analyze', input: 'x.bin' }, { dir: '/s/j', probes: [{ ...probe(1), video: null }] }), 'no sound or picture')
  equal(specInputs({ op: 'analyze', input: 'a.mp4' }), ['a.mp4'])
  throws(() => validateSpec({ op: 'analyze', input: 'a.mp4', silenceDb: 5 }), 'silenceDb must be a number from -120 to 0')
  throws(() => validateSpec({ op: 'analyze', input: 'a.mp4', silenceMs: 0 }), 'silenceMs must be a number from 1')
  throws(() => validateSpec({ op: 'analyze', input: 'a.mp4', sceneThreshold: 101 }), 'sceneThreshold must be a number from 0 to 100')
  throws(() => validateSpec({ op: 'analyze', input: '../a.mp4' }), 'Invalid')
})

test('waveform and audio: argv, outputs and what they refuse', () => {
  equal(buildPlan({ op: 'waveform', input: 'm.wav', size: { width: 600, height: 80 }, color: '#4F46E5', output: 'w.png' }, { dir: '/s/j', probes: [fileProbe(2000)] }).args, [
    '-i', '/s/j/m.wav',
    '-filter_complex', '[0:a:0]aformat=channel_layouts=mono,showwavespic=s=600x80:colors=0x4f46e5[wave]',
    '-map', '[wave]', '-frames:v', '1', '-update', '1', '/s/j/w.png',
  ])
  assert(graphOf(buildPlan({ op: 'waveform', input: 'm.wav', size: { width: 600, height: 80 }, output: 'w.png' }, ctx)).includes('colors=white[wave]'))
  assert(graphOf(buildPlan({ op: 'waveform', input: 'm.wav', size: { width: 600, height: 80 }, color: 'Orange', output: 'w.png' }, ctx)).includes('colors=orange[wave]'))
  throws(() => buildPlan({ op: 'waveform', input: 'c.mp4', size: { width: 60, height: 8 }, output: 'w.png' }, { dir: '/s', probes: [probe(24)] }), 'has no sound to draw')
  throws(() => validateSpec({ op: 'waveform', input: 'm.wav', size: { width: 60, height: 8 }, output: 'w.jpg' }), 'must be a .png file')
  throws(() => validateSpec({ op: 'waveform', input: 'm.wav', size: { width: 60, height: 8 }, color: 'rgb(1,2,3)', output: 'w.png' }), 'color must be a hex colour')
  throws(() => validateSpec({ op: 'waveform', input: 'm.wav', size: { width: 0, height: 8 }, output: 'w.png' }), 'size width')

  const cut = buildPlan({ op: 'audio', input: 'in.mp4', fromMs: 800, toMs: 1500, gainDb: -3, fadeInMs: 50, fadeOutMs: 100, output: 'cut.m4a' }, { dir: '/s/j', probes: [withAudio(48)] })
  equal(cut.args, [
    '-i', '/s/j/in.mp4', '-map', '0:a:0', '-vn',
    '-af', 'atrim=start=0.8:end=1.5,asetpts=PTS-STARTPTS,volume=-3dB,afade=t=in:d=0.05,afade=t=out:st=0.6:d=0.1',
    '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '/s/j/cut.m4a',
  ])
  equal(cut.outputs, ['cut.m4a'])
  // levelled, then faded; a .wav is PCM
  const wav = buildPlan({ op: 'audio', input: 'm.wav', fromMs: 1000, toMs: 3000, loudness: { integrated: -16, truePeak: -1.5 }, fadeInMs: 200, output: 'cut.wav' }, { dir: '/s/j', probes: [fileProbe(6000)] })
  equal(wav.args, [
    '-i', '/s/j/m.wav', '-map', '0:a:0', '-vn',
    '-af', 'atrim=start=1:end=3,asetpts=PTS-STARTPTS,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,afade=t=in:d=0.2',
    '-c:a', 'pcm_s16le', '-ar', '48000', '/s/j/cut.wav',
  ])
  throws(() => buildPlan({ op: 'audio', input: 'c.mp4', fromMs: 0, toMs: 500, output: 'cut.m4a' }, { dir: '/s', probes: [probe(24)] }), 'has no sound to cut')
  throws(() => validateSpec({ op: 'audio', input: 'a.mp4', fromMs: 500, toMs: 100, output: 'cut.m4a' }), 'toMs must be after fromMs')
  throws(() => validateSpec({ op: 'audio', input: 'a.mp4', fromMs: 0, toMs: 100, output: 'cut.mp3' }), 'must be a .m4a (AAC) or .wav file')
  throws(() => validateSpec({ op: 'audio', input: 'a.mp4', fromMs: 0, toMs: 100, fadeInMs: 80, fadeOutMs: 80, output: 'cut.m4a' }), 'fades are longer than the piece')
  throws(() => validateSpec({ op: 'audio', input: 'a.mp4', fromMs: 0, toMs: 100, gainDb: 99, output: 'cut.m4a' }), 'gainDb must be a number from -60 to 24')
  throws(() => validateSpec({ op: 'audio', input: 'a.mp4', fromMs: 0, toMs: 100, loudness: { integrated: -50, truePeak: -1 }, output: 'cut.m4a' }), 'loudness')
})

test('analysis parser: the filters\' recorded logs, whatever order they come in', () => {
  equal(parseAnalysis(SCENES_LOG, 3000), { durationMs: 3000, loudness: { integrated: -22.7, truePeak: -20.1, range: 20 }, silences: [[1, 2.500062]], sceneChanges: [1] })
  // digital silence: a -inf true peak becomes the floor, and the silence is closed after the summary
  equal(parseAnalysis(SILENT_LOG, 2000), { durationMs: 2000, loudness: { integrated: -70, truePeak: -120, range: 0 }, silences: [[0, 2]], sceneChanges: [] })
  // an FFmpeg that never closes it: the silence runs to the end of the file
  equal(parseAnalysis(OPEN_SILENCE_LOG, 2000).silences, [[0, 2]])
  // no sound: no loudness, no silences
  equal(parseAnalysis(PICTURE_ONLY_LOG, 1000), { durationMs: 1000, loudness: null, silences: [], sceneChanges: [] })
  // per-frame ebur128 lines (a running I and LRA) are not the summary
  equal(parseAnalysis(FRAME_LOG, 2000), { durationMs: 2000, loudness: { integrated: -22.4, truePeak: -20.4, range: 0 }, silences: [[1, 2]], sceneChanges: [] })
  // several findings, in order; a start below zero is clamped
  const many = [
    '[Parsed_silencedetect_1 @ 0x1] silence_start: -0.0013',
    '[Parsed_silencedetect_1 @ 0x1] silence_end: 0.5 | silence_duration: 0.5013',
    '[Parsed_scdet_2 @ 0x2] lavfi.scd.score: 15.2, lavfi.scd.time: 2.5',
    '[Parsed_silencedetect_1 @ 0x1] silence_start: 4',
    '[Parsed_scdet_2 @ 0x2] lavfi.scd.score: 99.9, lavfi.scd.time: 7.25',
    '[Parsed_silencedetect_1 @ 0x1] silence_end: 6 | silence_duration: 2',
    'Stream mapping:',
  ].join('\n')
  equal(parseAnalysis(many, 9000), { durationMs: 9000, loudness: null, silences: [[0, 0.5], [4, 6]], sceneChanges: [2.5, 7.25] })
})

// Stand-in for ffmpeg and ffprobe in the server tests: `bun run fake-ffmpeg.ts <ffmpeg|ffprobe> ...args`.
// Behavior is chosen by the input file name in the args: "slow" runs until `q` on stdin or a kill, "fail" exits 1, and a "sound"
// file has an audio stream for ffprobe. An `analyze` command (its filters are in the args) logs a recorded run to stderr, as the
// real filters do, and writes no file.
import { writeFile } from 'node:fs/promises'
import { SCENES_LOG } from './analysis-samples.ts'

const [tool, ...args] = process.argv.slice(2)
const joined = args.join(' ')

if (tool === 'ffprobe') {
  console.log(JSON.stringify({
    streams: [
      { codec_type: 'video', codec_name: 'h264', width: 640, height: 360, avg_frame_rate: '24/1', nb_frames: '48', pix_fmt: 'yuv420p' },
      ...joined.includes('sound') ? [{ codec_type: 'audio', codec_name: 'aac', channels: 2, sample_rate: '48000' }] : [],
    ],
    format: { duration: '2.0', size: '1234', format_name: 'mov,mp4' },
  }))
  process.exit(0)
}
if (args.includes('-version')) {
  console.log('ffmpeg version 7.1-fake')
  process.exit(0)
}
const output = args[args.length - 1]
if (joined.includes('fail')) {
  console.error('fake: first line\nfake: Conversion failed!')
  process.exit(1)
}
if (joined.includes('slow')) {
  let quit = false
  ;(async () => {
    for await (const _ of Bun.stdin.stream()) {
      quit = true
      break
    }
  })()
  for (let i = 1; !quit && i < 600; i++) {
    console.log(`frame=${i}\nout_time_us=${i * 41666}\nspeed=1.0x\nprogress=continue`)
    await new Promise((resolve) => setTimeout(resolve, 50))
  }
  process.exit(255)
}
if (joined.includes('ebur128') || joined.includes('scdet')) {
  console.error(SCENES_LOG)
  console.log('frame=48\nout_time_us=2000000\nspeed=2.0x\nprogress=end')
  process.exit(0)
}
await writeFile(output.replace('%d', '1'), new TextEncoder().encode('0123456789abcdefghij'))
console.log('frame=24\nout_time_us=1000000\nspeed=2.0x\nprogress=continue')
console.log('frame=48\nout_time_us=2000000\nspeed=2.0x\nprogress=end')

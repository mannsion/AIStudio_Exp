// Recorded stderr of `analyze` runs (FFmpeg 9.0's own words, trimmed to the filters' lines; the filters log the same in 7.1): the
// parser tests read them and the fake ffmpeg prints one, so the server test goes through the same text.

/** A 3 s clip: bars for 1 s then a test pattern (one scene change at 1 s); sound for 1 s, silence for 1.5 s, sound again. */
export const SCENES_LOG = [
  'Input #0, mov,mp4,m4a,3gp,3g2,mj2, from \'scenes.mp4\':',
  '  Duration: 00:00:03.00, start: 0.000000, bitrate: 264 kb/s',
  '  Stream #0:0[0x1](und): Video: h264 (Constrained Baseline) (avc1 / 0x31637661), yuv420p(tv, bt470bg/unknown/unknown, progressive), 160x90 [SAR 1:1 DAR 16:9], 188 kb/s, 24 fps, 24 tbr, 12288 tbn (default)',
  '  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 67 kb/s (default)',
  'Stream mapping:',
  '  Stream #0:0 (h264) -> scdet:default',
  '  Stream #0:1 (aac) -> ebur128:default',
  '  silencedetect:default -> Stream #0:0 (pcm_s16le)',
  '  scdet:default -> Stream #0:1 (wrapped_avframe)',
  'Press [q] to stop, [?] for help',
  '[Parsed_scdet_2 @ 0x7f6b88006a00] lavfi.scd.score: 30.153, lavfi.scd.time: 1',
  '[Parsed_silencedetect_1 @ 0x7f6b88006780] silence_start: 1',
  '[Parsed_silencedetect_1 @ 0x7f6b88006780] silence_end: 2.500062 | silence_duration: 1.500062',
  '[Parsed_ebur128_0 @ 0x7f6b880063c0] Summary:',
  '',
  '  Integrated loudness:',
  '    I:         -22.7 LUFS',
  '    Threshold: -33.0 LUFS',
  '',
  '  Loudness range:',
  '    LRA:        20.0 LU',
  '    Threshold: -44.8 LUFS',
  '    LRA low:   -44.8 LUFS',
  '    LRA high:  -24.8 LUFS',
  '',
  '  True peak:',
  '    Peak:      -20.1 dBFS',
  '[out#0/null @ 0x5645cc3e5d80] video:30KiB audio:562KiB subtitle:0KiB other streams:0KiB global headers:0KiB muxing overhead: unknown',
].join('\n')

/** Two seconds of digital silence: the summary's floor values (`-inf` true peak), and the silence closed after the summary. */
export const SILENT_LOG = [
  '[Parsed_silencedetect_1 @ 0x7f7010004280] silence_start: 0',
  '[Parsed_ebur128_0 @ 0x7f7010003ec0] Summary:',
  '',
  '  Integrated loudness:',
  '    I:         -70.0 LUFS',
  '    Threshold:   0.0 LUFS',
  '',
  '  Loudness range:',
  '    LRA:         0.0 LU',
  '    Threshold:   0.0 LUFS',
  '    LRA low:     0.0 LUFS',
  '    LRA high:    0.0 LUFS',
  '',
  '  True peak:',
  '    Peak:       -inf dBFS',
  '[Parsed_silencedetect_1 @ 0x7f7010004280] silence_end: 2 | silence_duration: 2',
].join('\n')

/** The same run on an FFmpeg that never closes a silence at the end of the file (the start is logged, no end). */
export const OPEN_SILENCE_LOG = SILENT_LOG.split('\n').filter((line) => !line.includes('silence_end')).join('\n')

/** A picture with no sound: only the filters' stream mapping, no findings. */
export const PICTURE_ONLY_LOG = [
  'Stream mapping:',
  '  Stream #0:0 (h264) -> scdet:default',
  '  scdet:default -> Stream #0:0 (wrapped_avframe)',
].join('\n')

/** A 2 s file (1 s of tone, then silence) with `ebur128`'s per-frame lines left on (framelog not quiet): their `I:` and `LRA:` are not the summary's. */
export const FRAME_LOG = [
  '[Parsed_ebur128_0 @ 0x7ff148003e00] t: 0.0999792  TARGET:-23 LUFS    M:-120.7 S:-120.7     I: -70.0 LUFS       LRA:   0.0 LU  FTPK: -20.4 -20.4 dBFS  TPK: -20.4 -20.4 dBFS',
  '[Parsed_ebur128_0 @ 0x7ff148003e00] t: 0.199979   TARGET:-23 LUFS    M:-120.7 S:-120.7     I: -70.0 LUFS       LRA:   0.0 LU  FTPK: -20.4 -20.4 dBFS  TPK: -20.4 -20.4 dBFS',
  '[Parsed_silencedetect_1 @ 0x7ff1480041c0] silence_start: 1',
  '[Parsed_ebur128_0 @ 0x7f1728003e00] Summary:',
  '',
  '  Integrated loudness:',
  '    I:         -22.4 LUFS',
  '    Threshold: -32.8 LUFS',
  '',
  '  Loudness range:',
  '    LRA:         0.0 LU',
  '    Threshold:   0.0 LUFS',
  '    LRA low:     0.0 LUFS',
  '    LRA high:    0.0 LUFS',
  '',
  '  True peak:',
  '    Peak:      -20.4 dBFS',
  '[Parsed_silencedetect_1 @ 0x7ff1480041c0] silence_end: 2 | silence_duration: 1',
].join('\n')

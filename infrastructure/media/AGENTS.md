# Media infrastructure

Read the repository `AGENTS.md` first. This is the FFmpeg service behind Video (Scratch and Scripts):
probe, frame grabs and contact sheets, thumbnails, transcodes, loudness normalization, frame-exact assembly (transitions, speed, tracks, titles), loudness/silence/scene analysis, waveforms and audio cuts. Its HTTP contract lives in
`contracts/api.ts` (dependency-free; Conductor's `media` engine plugin and the app import it). Keep them in sync.

## What it is

- A small Bun server (`server/`: `main.ts`, `handler.ts`, `jobs.ts`, `config.ts`, `mime.ts`) over a typed FFmpeg
  library (`lib/ffmpeg/`), in a Debian trixie image with FFmpeg 7.1 from apt (CPU-only, x264/x265/SVT-AV1; no GPU claim,
  no published port). Gateway route: `<gateway>/media`. Compose: `infrastructure/configuration/services/media/compose.yaml`.
- No FFI, decided: libav's ABI changes between versions and a crash would kill the host process. The FFmpeg CLI is the
  stable interface; the work is a pure spec -> argv builder plus a runner.

## Library (`lib/ffmpeg/`)

- `names.ts`: scratch name and job id validation (`[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}`: one segment, no `..`, no leading dot, no `.part`; a colon or slash is refused, so callers build ids from UUIDs and dashes); `SpecError`.
- `common.ts`: the plan types (`BuildContext`, `Plan`), the 48 kHz rate every sound runs at, number and range checks (`within`), the `loudnorm` filter, colours (`colorArg`: `#RRGGBB[AA]`, `0xRRGGBB[AA]` or a colour name, nothing else reaches a filter string) and escapes (`graphEscape`: free text for an option inside `-filter_complex`, escaped once for the filter's options and again for the graph, since FFmpeg unescapes both).
- `args.ts`: pure `validateSpec` and `buildPlan(spec, ctx)` -> `{ args, outputs, collect?, totalFrames }` for every op but `probe`. No I/O;
  probes come in through the context, one per input in `specInputs` order (an assembly's clips, then its track clips). Per-clip audio is `clipAudio`.
  Loudness: `normalize` brings one clip's sound to an EBU R128 target (`loudness: { integrated LUFS -36..-5, truePeak dBTP -9..0 }`,
  single-pass `loudnorm` with LRA 11, back at 48 kHz, AAC 192k / Opus for .webm) and copies the picture untouched; a clip
  without sound is copied. `assemble` takes the same optional `loudness` for the whole film after the cuts and the tracks. Video levels
  every take to -16 LUFS / -1.5 dBTP as it saves it (H3's own levels vary from about -47 to -36 dB mean) and its renders too.
  `loudnorm` works in 100 ms blocks, so a levelled film's sound can end up to 100 ms longer than its picture.
- `assemble.ts`: the `assemble` op: validation (`validateAssemble`) and the plan (`assemblePlan`), described under Ops.
- `sound.ts`: the `analyze`, `waveform` and `audio` ops, `parseAnalysis` (stderr -> `MediaAnalysis`) and `tempoSteps` (the `atempo` chain of a speed).
- `presets.ts`: codec x quality -> encoder args. h264 libx264: final crf 16 slow, proxy crf 23 veryfast, intermediate
  crf 8 medium; hevc libx265; av1 libsvtav1. Always `-pix_fmt yuv420p`; `+faststart` for mp4/mov. An assemble's `crf` replaces the preset's
  (h264/hevc 0-51, av1 0-63); tags outside the ones mp4 keeps (`MP4_TAGS`) add `+use_metadata_tags` to its movflags.
- `probe.ts`: `ffprobe -print_format json` -> `MediaProbe`.
- `run.ts`: spawns with `-hide_banner -nostats -progress pipe:1 -y`, parses progress blocks (`out_time_ms` is
  microseconds), cancels by `q` on stdin then SIGKILL after 3 s, keeps the last 40 stderr lines for the error, and with
  `collectStderr` (`analyze`) all of stderr (up to 16 MB) for the parser.

## Ops

- `probe`; `frames` (timestamps use accurate per-input `-ss` seeks, or `fps=1/every`; frames fit inside `size`;
  `sheet` = each timestamp's input trimmed to its first frame (`concat` plays inputs whole, so untrimmed every tile came from the first), scaled, concatenated and tiled; labels only if a font exists); `thumbnail`; `transcode` (video only, audio dropped).
- `assemble`: per clip `trim=start_frame/end_frame,setpts=PTS-STARTPTS`, `fps=<out>` (no blending), scale to fit +
  pad + `setsar=1` + `format=yuv420p`, `concat`, preset encode. `trimEndFrames` needs the clip's frame count (probed). `clipAudio: 'keep'` (default `none` = silent, `-an`) cuts each clip's audio to exactly its output frames (silence for clips without audio, 48 kHz stereo, AAC or Opus for .webm), pins each video segment to that frame count (`tpad`+`trim`) and optionally dips the audio at cuts (`audioFadeMs`, 0..2000, length-preserving); it needs probes for every clip. Each exact-length segment states its `fps` again after the trim, since FFmpeg 7.1's `xfade` refuses an unknown frame rate; a `concat` that feeds an `xfade` is followed by `fps` too (`concat` leaves a 1/1000000 time base, which `xfade` refuses next to a clip's 1/fps). The film is one `concat` when every join is a plain cut, and is built join by join (`concat`, `xfade`, `acrossfade`) when any join blends.
  - **Joins** (a clip's `transition` and `overlapFrames`, at least 1 and fewer than either clip keeps): `cut` (default); `dissolve`: the clip starts that many frames before the previous part ends and the two crossfade, picture `xfade=fade`, sound `acrossfade` (Video › Scratch's stitch uses it for a continuation, whose opening frames H3 draws again close to but never exactly the take before, so a cut there jumps); `xfade` with `xfade` naming any transition of FFmpeg 7.1's set (`MEDIA_XFADES`, 58 names: `wipeleft`, `slideup`, `circleopen`, `pixelize`, `zoomin`…); `dip` (`dipColor` black, the default, or white): `xfade` with `fadeblack` or `fadewhite`, the first half of the overlap fading out and the second fading in. The sound of a dissolve or an xfade crossfades with `acrossfade` on `audioCurve` (any of `AUDIO_CURVES`, FFmpeg's 24 names, default `tri`); the sound of a dip cuts at the middle of the overlap with a fade out and a fade in of half of it on the same curve.
  - **Per clip**: `speed` (0.25 to 4): picture `setpts=PTS/speed` then `fps` (frames dropped or repeated, never blended), sound an `atempo` chain (`tempoSteps`: each factor within 0.5-2, pitch kept), the segment pinned back to 48 kHz after it (`atempo` takes no planar samples, so FFmpeg converts around it and, with `loudnorm` later in the graph, moved the rate up to 192 kHz right after it, which turned the sample counts that fix the segment's length into a quarter of the time); the clip's output frames follow (`frames / rate / speed * fps`). `freezeEndFrames`: `tpad=stop_mode=clone` holds the last frame, and the held frames are silent (a hold counts in the clip's length). `gainDb` (-60 to 24): `volume` on the clip's own sound (a silent film has none to gain). `audioOffsetFrames`: J and L cuts, see below.
  - **J and L cuts**: `audioOffsetFrames` of a clip moves its own sound against its picture, as the Stitch timeline draws it: negative, the sound starts that many frames before its picture (a J cut); positive, after it, and it runs on over the next clip (an L cut). The whole of the clip's own sound (at its speed and gain) is placed rigidly on the film's timeline at its picture's start plus the offset, so it is out of step with its picture by that much; its slot in the joined sound is silence (the gap is filled with it), and the film keeps its length. A moved sound stays within the clips beside its own (not before the start of the previous clip's picture, not past the end of the next one's) and the film, and plays over whatever is there: it is summed with the joined sound (`amix normalize=0`, the joined sound first so it sets the length) and faded at its edges by `audioFadeMs`. It works on any clip, a blend included; a clip with no sound has nothing to move. The ducking tracks listen to the sum.
  - **Tracks** (`audio`, up to 16, each a `kind` with `clips`): each clip is `[n:a:0]` cut to `inMs`/`outMs` (`atrim`), gained, faded, delayed to `startMs` (`adelay`, in milliseconds, so it holds at any sample rate the graph negotiates); a track's clips are mixed with `amix normalize=0`, the track gained by `gainDb`, padded and cut to the film's length (which needs every clip's length, so the probes). A track with `duck: { amountDb }` (0-40) listens to a copy of the clips' sound (`asplit`) through `sidechaincompress` (ratio 2-20 and the threshold derived from the amount, attack 20 ms, release 400 ms; measured within half a dB from 3 to 40 dB on dialogue at about -18 dBFS RMS, a take levelled to -16 LUFS; louder dialogue ducks more); `duck` needs `clipAudio: 'keep'` (and plays whole when no clip has sound). The clips' sound and the tracks are summed with `amix normalize=0` (levels are the spec's; there is no limiter) and the film's `loudness` is applied to the sum. Track inputs follow the clips' in the job (`specInputs`) and the tracks work without `clipAudio` (a film with only tracks is not silent).
  - **Titles** (`titles`, up to 64): `drawtext` after the cuts with the service font (`MEDIA_FONT`; a plan without one refuses titles), `expansion=none` (the text is literal), text escaped with `graphEscape`, the position `center`, `top` or `lower-third` (left, with a translucent box), `size` in pixels of the output frame (8-600), `color`, a soft shadow, and `fadeMs` as an `alpha` ramp in and out of its `startMs`..`endMs`. A line break in the text is a line break. The font is DejaVu Sans: no CJK glyphs.
  - **The whole film**: `fadeInFrames` / `fadeOutFrames` fade the picture (`fade`) and the sound (`afade`, after the loudness so it reaches silence) at the ends, over titles too; `crf` overrides the preset's; `metadata` writes `-metadata key=value` tags (up to 32; keys a letter then letters, digits, `_` or `-`; values up to 4000 characters) and drops the first input's own tags (`-map_metadata -1`). The filter graph may not pass 120000 characters (one argument is capped at 128 KiB on Linux): a bigger film is assembled in parts.
  - Every `-filter_complex` segment that fixes a length counts samples at 48 kHz and renumbers its timestamps (`asetpts=N/SR/TB`) so the mix, `loudnorm` and the encoder place it.
- `analyze`: one pass over a clip or audio file, `[0:a:0]ebur128=peak=true:framelog=quiet,silencedetect=noise=<silenceDb>dB:duration=<silenceMs>` and `[0:v:0]scdet=threshold=<sceneThreshold>` to the null muxer (defaults -45 dB, 400 ms, 10; a file without sound has no loudness or silences, one without picture no scene changes). The findings are in the filters' log: the runner collects stderr and `parseAnalysis(stderr, durationMs)` reads it (silences from `silence_start`/`silence_end`, a silence still open at the end running to the file's end, scene changes from `lavfi.scd.time`, the `ebur128` summary's `I`, `LRA` and true `Peak`; `-inf` becomes -120) into the status's `analysis: { durationMs, loudness, silences, sceneChanges }` (seconds; `loudness` null without sound). No output file.
- `waveform`: a `.png` picture of the sound (mixed to mono, `showwavespic`, `color` default white, transparent background). `audio`: a piece of a file's sound as its own `.m4a` (AAC) or `.wav`: `atrim` `fromMs`..`toMs`, `gainDb`, optional `loudness` (`loudnorm`), then the fades so they start and end in silence.

## Server

- Scratch files `SCRATCH_DIR/<job>/<name>` (streamed PUT via a `.part` rename, GET with Range, `DELETE /files/:job`).
  The job id is the scratch folder: upload inputs under the id, submit the job with that id, outputs land beside them.
- Jobs: FIFO queue, `MEDIA_PARALLEL` (default 2) at once, idempotent by id, SSE `status` events, cancel.
  Finished status stays in memory until its files are deleted or 24 h pass. A `probe` job's result is `probe` and an `analyze` job's `analysis` on the status; `assemble`, `transcode`, `normalize`, `analyze`, `waveform` and `audio` probe their inputs first (the plan needs frame counts and which streams exist).
  Env: `MEDIA_PORT` (8791), `MEDIA_BIND`,
  `SCRATCH_DIR`, `MEDIA_FONT` (the Dockerfile sets DejaVu Sans from `fonts-dejavu-core`: contact sheet labels and titles), `FFMPEG_BIN` / `FFPROBE_BIN` (a path, or a JSON array command + leading args, which is
  how tests run a Bun fake).
- Container: read-only root, tmpfs `/tmp`, all capabilities dropped, non-root `MEDIA_UID`/`MEDIA_GID` (default 1000).
  `infrastructure/media/data/scratch` must be writable by that user.

## Testing

`bun run media:test` (root task) or `bun run test` here: argv snapshots (every assemble field and the sound ops), the analysis parser on recorded stderr (`tests/analysis-samples.ts`, also what the fake prints for an `analyze` run), progress parser, name validation, and the
server against `tests/fake-ffmpeg.ts` (submit to done, failure, cancel, idempotency, Range, analyze, waveform and audio jobs, titles with and without a font). Real FFmpeg is not needed.

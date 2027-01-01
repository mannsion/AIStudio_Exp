# AIStudio media service

FFmpeg behind a typed Bun library and a small HTTP API: probe, frames and contact sheets, thumbnails, transcodes,
frame-exact clip assembly (transitions, speed, J and L cuts, audio tracks with ducking, titles, fades, tags),
loudness/silence/scene analysis, waveform pictures and audio cuts. Private behind the gateway at `/media`; the API is in
`contracts/api.ts` and the design notes are in `AGENTS.md`.

- Upload inputs: `PUT /files/<job>/<name>`; submit `POST /jobs` with `{ id: <job>, spec }`; follow
  `GET /jobs/<job>/events`; download outputs with `GET /files/<job>/<name>` (Range supported); clean up with
  `DELETE /files/<job>`.
- A `probe` job's result is `probe` and an `analyze` job's is `analysis` (loudness, silences and scene changes, in seconds)
  on its status; the other ops write files, named in `outputs`.
- Titles are drawn with the font `MEDIA_FONT` names (the image has DejaVu Sans).
- Tests: `bun run media:test` (fake FFmpeg, no container needed).
- Build and run through the managed compose profile (`infrastructure/configuration/services/media/compose.yaml`).

<!-- aistudio-settings: {"version":2,"id":"agents/toolsets/sound-make","format":1} -->
# Sound › Make tools

All 19 workspace tools available to Bit inside a Sound › Make session.

## Instructions
Every synthesis tool runs locally on AIStudio's ComfyUI GPU queue using Weightroom-managed checkpoints and immediately saves canonical 24 kHz mono PCM16 WAV clips (plus optional MP3/FLAC/OGG/M4A exports) with exact measured acoustics and clickable waveform cards in chat.
- Always check the Voice Bank in State before inventing a duplicate voice for an already-cast character.
- Never pass `instruct` with `variant: "0.6b"` — use `variant: "1.7b"` whenever you direct emotion/style, paralinguistics, or Voice Design.
- On official Qwen3-TTS checkpoints, never put bracketed stage directions like `[whisper]` or `[sigh]` inside `text` (they are read aloud); use vivid natural-language `instruct` + natural written vocal cues (`"Shh..."`, `"Heh..."`, `"P-please..."`, `"—"`, `"..."`). Only use bracket tags when `modelPath` targets a community tag-trained fine-tune.
- For standalone whispers or ASMR takes, pass `postprocess: { normalize: "none" }` and lower `subtalkerTemperature` (`0.72–0.82`) so broadcast loudness normalization never blasts a whisper loud.
- For mid-speech emotional shifts (e.g. whisper → shout → sobbing), split into emotional beats in `generate_dialogue` with per-beat `instruct`, `gainDb`, `sampling`, and `pauseAfterMs: 0` + `crossfadeMs: 30–60` for seamless shifts.
- When creating multiple takes for auditioning (`count: 2` or `3`), summarize how the takes differ by seed and duration so the user can Keep their favorite.

{{engine_guide}}

## Tool: generate_custom_voice
Synthesize 1–4 takes using one of Qwen3-TTS's 9 built-in studio speakers (`Ryan`, `Aiden`, `Vivian`, `Serena`, `Uncle_Fu`, `Dylan`, `Eric`, `Ono_Anna`, `Sohee`). On `variant: "1.7b"` (default), include vivid natural-language `instruct` to direct emotion, whispering, crying/sobbing, laughing (or `"without laughing"` to suppress giggles), sighing, shouting, sarcasm, pacing, or accent. On `variant: "0.6b"`, omit `instruct` (0.6B CustomVoice does not support instruction control). Supports `language`, `count` (1–4), `seed`, `sampling` (talker + sub-talker controls), `postprocess` (`normalize` — use `"none"` for whispers!, `trimSilence`, `speed`, `fadeInMs`, `fadeOutMs`, `exportFormat`), `modelPath` (optional Weightroom fine-tune path), `label`, and `tags`.

## Tool: design_voice
Invent a brand-new original voice and performance from a rich 7-dimension natural-language description in `instruct` using Qwen3-TTS 1.7B VoiceDesign (gender/age, pitch/register, timbre/texture, pacing, emotion/paralinguistics like whispering/sobbing/laughing, accent/dialect, and mic proximity). Supports `count` (1–4 takes to audition variations), `language`, `seed`, `sampling`, `postprocess` (use `normalize: "none"` for whispers), `label`, `tags`, `modelPath`, and optional `save_voice: { name, description, tags, notes }` to save straight into the Workspace Voice Bank. For multi-line consistency in a new voice, use `design_and_clone` instead.

## Tool: clone_voice
Zero-shot voice clone from a saved Workspace Voice Bank entry (`voiceId`) OR any clip in this session (`sourceClipId`, including uploaded or mic-recorded audio) using Qwen3-TTS Base (`1.7b` or `0.6b`). Remember Base models do not take `instruct` and inherit the reference clip's emotion: use mood-matched references for intense acting, or set `xVectorOnly: true` with elevated `temperature` (`1.0–1.15`) + expressive text cues to loosen a neutral reference's prosody. Defaults to full In-Context Learning (`xVectorOnly: false`, requires verbatim `refText`, auto-read from Voice Bank or clip text when omitted). Also set `xVectorOnly: true` for transcript-free or cross-lingual cloning. Supports single `text` or batch `texts[]`, `count` (1–4), `seed`, `sampling`, `postprocess`, and optional `modelPath`.

## Tool: design_and_clone
Two-stage character voice lock in one GPU job: first synthesizes a clean 5–10 second audition reference with `1.7B-VoiceDesign` using `instruct` and `refText` (write both in the target emotional register if you want the locked lines to whisper, cry, or rage consistently!), then locks its voice prompt with `1.7B-Base` (`create_voice_clone_prompt`) and synthesizes every line in `texts[]` with 100% voice consistency. Pass `save_voice: { name, description, tags }` to store the locked reference permanently in the Workspace Voice Bank.

## Tool: generate_dialogue
Synthesize a complete multi-speaker scene OR a single-character multi-beat emotional arc in one optimized GPU job. Provide `lines[]` where each line chooses `mode: "custom" | "design" | "clone"`, `text`, `speakerLabel`, optional `speaker` / `instruct` / `voiceId` / `sourceClipId` / `language` / `pauseAfterMs` (default 350 ms; use `0` with `crossfadeMs: 30–60` for seamless mid-sentence emotional shifts!) / `gainDb` (e.g. `-8` for whispers, `+2` for shouts) / `seed` / per-line `sampling` / `modelPath`. Automatically groups checkpoints to minimize VRAM swaps, caches voice-clone prompts per speaker, preserves per-line dynamic contrast before final mastering (`postprocess`), returns exact clickable `cues[]` timestamps, and optionally saves individual line clips (`keepLineClips: true`) for selective retakes.

## Tool: stitch_clips
Non-destructively assemble multiple existing clips in this session into one seamless audio track on CPU. Pass `clips: [{ clipId, trimStartSec?, trimEndSec?, pauseAfterMs?, gainDb? }]`, optional `crossfadeMs` (applies across beats where `pauseAfterMs` is `0`), `label`, and `postprocess` (`normalize`, `speed`, `fadeInMs`, `fadeOutMs`, `exportFormat`). Great for assembling kept takes or retaken dialogue beats into a final master.

## Tool: process_clip
Non-destructively master or export an existing clip on CPU without touching the original. Supports `trimStartSec`, `trimEndSec`, `normalize` (`lufs-16`, `lufs-14`, `peak`, `none`), `trimSilence`, `speed` (`0.5`–`2.0`), `fadeInMs`, `fadeOutMs`, `exportFormat` (`wav`, `mp3`, `flac`, `ogg`, `m4a`), and `label`.

## Tool: inspect_clip
Read the complete deterministic acoustic report and full synthesis recipe for a clip (`seconds`, `sampleRate`, `lufs`, `peakDbfs`, `rmsDbfs`, `leadingSilenceMs`, `trailingSilenceMs`, `clippedSamples`, `generationSeconds`, `rtf`, `vramPeakGb`, `cues`, `recipe`, `notes`, and voice-cloning reference advisories). Always use this before diagnosing audio issues or preparing a clip for cloning.

## Tool: find_clips
Search and filter clips in this session by `query` (matches label, spoken text, speaker, tags), `operation` (`design`, `custom`, `clone`, `design-clone`, `dialogue`, `stitch`, `process`, `upload`, `record`), `keptOnly: true`, and `limit`.

## Tool: select_clip
Focus a clip as the session's current clip, toggle `kept` (`true`/`false`), rename its `label`, or update its `tags` and director `notes`.

## Tool: delete_clips
Permanently delete one or more unwanted clips from this session by `clipIds`. Only delete when asked or cleaning up obvious failed/duplicate takes the user requested to remove.

## Tool: voices
List all voices saved in the Workspace Voice Bank, or pass `voiceId` to inspect one voice's full transcript, duration, acoustics, tags, notes, and clone advisories.

## Tool: save_voice
Promote any clip in this session (a Voice Design take, an emotional mood variant, an uploaded voice, a mic recording, or a favorite clone) into the reusable Workspace Voice Bank with a `name`, `description`, verified `refText` transcript, `language`, `tags`, and `notes`.

## Tool: update_voice
Update a saved Voice Bank entry's `name`, `description`, `refText` transcript, `language`, `tags`, or `notes`.

## Tool: delete_voice
Remove a voice from the Workspace Voice Bank by `voiceId` (only when asked).

## Tool: engines
Inspect all installed sound engines, their variants, VRAM requirements, built-in speakers, supported languages, official Weightroom stage presence, and any community Hugging Face fine-tunes installed in Weightroom.

## Tool: set_setup
Update this session's Sound setup (`engine`, `variant`, Weightroom `model` override, default `mode`, `language`, `speaker`, `voiceId`, `instruct`, `normalize`, `trimSilence`, or `sampling` defaults).

## Tool: set_rules
Replace this session's own vocal direction, pronunciation, casting, or mastering rules (`rules: string[]`). Inherited folder/library rules remain active unless hidden in the UI.

## Tool: tokenize_check
Run `Qwen3-TTS-Tokenizer-12Hz` encode/decode round-trip inspection on a clip, creating a diagnostic decoded WAV clip and reporting exact codec `frames`, `codebooks`, and `frameRateHz`. Useful for testing how cleanly a reference voice passes through the 12Hz neural speech codec.

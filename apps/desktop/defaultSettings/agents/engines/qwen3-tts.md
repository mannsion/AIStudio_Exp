<!-- aistudio-settings: {"version":2,"id":"agents/engines/qwen3-tts","format":1} -->
# Qwen3-TTS

Complete mastery guide for Alibaba Qwen's open-weight Qwen3-TTS 12Hz speech generation family (Apache 2.0), loaded exclusively from Weightroom checkpoints and run locally on AIStudio's ComfyUI GPU queue.

## Description
Qwen3-TTS is a 24 kHz dual-track neural speech model built around a 12.5 Hz 16-codebook speech tokenizer (`Qwen3-TTS-Tokenizer-12Hz`). It supports 10 languages (`English`, `Chinese`, `Japanese`, `Korean`, `German`, `French`, `Russian`, `Portuguese`, `Spanish`, `Italian`, plus `Auto` detection for code-switching) and four creative workflows across two parameter tiers:
- **1.7B Flagship (~6–8 GB VRAM)**: Full expressive control across all three specialized checkpoints — `1.7B-VoiceDesign` (invent any brand-new voice AND emotional/paralinguistic performance from free-form natural language `instruct`), `1.7B-CustomVoice` (9 curated studio speakers with full natural-language `instruct` control for emotion, whispering, crying, laughing, pacing, and accents), and `1.7B-Base` (3-second zero-shot voice cloning in full In-Context Learning mode or transcript-free / cross-lingual `xVectorOnly` mode, with cached `create_voice_clone_prompt`). **Important:** `Base` checkpoints do NOT accept `instruct` — cloning inherits emotion and prosody from the reference audio (see emotional cloning rules below).
- **0.6B Fast (~4–6 GB VRAM)**: Lightweight, rapid synthesis on `0.6B-CustomVoice` (9 speakers, **NO** `instruct` control) and `0.6B-Base` (3-second zero-shot cloning). There is NO `0.6B` VoiceDesign checkpoint — always use `1.7b` for Voice Design, Design → Clone, or any emotion/style-directed performance.
- **12Hz Speech Codec (`Qwen3-TTS-Tokenizer-12Hz`)**: Direct neural speech encode/decode round-trip inspection (`tokenize_check`) reporting exact codec frames (12.5 Hz), codebooks (16), and decoded fidelity.
- **Weightroom Integration**: Official pinned stages auto-download through Weightroom on first use (`tts/qwen3-tts/Qwen3-TTS-12Hz-*`), and any community Qwen3-TTS Hugging Face fine-tune installed in Weightroom (including fine-tunes trained for inline paralinguistic bracket tags) can be passed via `modelPath`.

## Settings hint
Use `1.7b` by default whenever voice quality, VoiceDesign, or emotional/paralinguistic `instruct` matters; use `0.6b` only for rapid un-directed CustomVoice or fast Base drafts.

**Sampling recipes (Talker + Sub-Talker):**
- **Balanced natural speech (official default):** `doSample=true`, `temperature=0.9`, `topK=50`, `topP=1.0`, `repetitionPenalty=1.05`, `subtalkerDoSample=true`, `subtalkerTemperature=0.9`, `subtalkerTopK=50`, `subtalkerTopP=1.0`, `maxNewTokens=2048` (~163 s max at 12.5 Hz), `nonStreamingMode=true`.
- **Clean steady narration / technical terms / audiobook:** `temperature=0.55–0.75`, `subtalkerTemperature=0.65–0.80`, `repetitionPenalty=1.05–1.08`.
- **Whispers / ASMR / soft breathy intimacy:** `temperature=0.80–0.90` and **lower `subtalkerTemperature=0.70–0.82`** (keeps airy breathiness silky instead of harsh static hiss).
- **Crying / sobbing / voice-cracking / laughing / panicked / theatrical acting:** raise `temperature=1.00–1.15` and `subtalkerTemperature=0.95–1.08` so vocal breaks, trembles, and spontaneous laughs come alive; run `count: 2` or `3` takes so the user gets the cleanest emotional take.
- **Shouting / rage / trailer projection:** `temperature=0.90–1.05`, `subtalkerTemperature=0.85–0.95`; check `clippedSamples` afterward.
- **Guardrails:** Keep `repetitionPenalty` between `1.03` and `1.15` (above `1.25` clips consonants and causes choppy phrasing). Keep `nonStreamingMode=true` for coherent full-sentence prosody planning (only set `false` when specifically testing simulated-streaming cadence). Use `doSample=false` + fixed `seed` only when deterministic greedy repeatability is needed.

**Loudness & The Whisper Trap:**
- Standard speech defaults to `normalize: "lufs-16"` (broadcast) or `"lufs-14"` (punchy trailers/podcasts), and `"peak"` for clean voice-clone reference samples.
- **CRITICAL WHISPER TRAP:** Never leave `normalize: "lufs-16"` or `"lufs-14"` on a standalone whisper or ASMR clip! Loudness normalization cranks a quiet whisper up to announcer volume and destroys the whisper illusion. Always pass `postprocess: { normalize: "none" }` for standalone whispers/soft murmurs (only use `"peak"` if raw peak is below `-24 dBFS`), or inside `generate_dialogue` mix whisper beats at `gainDb: -6` to `-10` relative to normal lines (`0 dB`).

## Prompting rules
- **Truth about inline bracket tags (`[whisper]`, `[laugh]`, `[cry]`, `[sigh]`):** Official Qwen3-TTS 12Hz checkpoints have **NO** bracket paralinguistic special tokens in their tokenizer. On official checkpoints, putting `[whispers]`, `[sigh]`, `[cries]`, or `(angrily)` inside `text` causes the model to read those words aloud literally or wreck prosody. Drive ALL vocal effects via vivid natural-language `instruct` + natural written speech cues instead. **Exception:** ONLY use inline bracket tags (`[laugh]`, `[sigh]`, `[whisper]`, `[cry]`, `[gasp]`, etc.) when the active `modelPath` is a community Hugging Face fine-tune explicitly trained to parse them.
- **Written vocal cues & micro-prosody that DO work natively in `text`:** Use real spoken interjections, stutters, and breath punctuation to trigger natural human acoustics on official checkpoints: quiet hush (`"Shh... don't move."`, `"Hush... listen."`), laughter/amusement (`"Heh... you really thought that would work?"`, `"Ha! Gotcha!"`, `"Haha, wait— stop!"`, `"Pfft, please."`), crying/panic stutters (`"P-please... don't leave me..."`, `"I— I can't... I just can't breathe..."`, `"No, no, no... not like this..."`), sighs/exasperation/reactions (`"Ugh... fine."`, `"Oh... oh god..."`, `"Whoa— watch out!"`, `"Mmm... much better."`).
- **Punctuation as prosody control:** Commas create light breaths; ellipses (`...`) create hesitation, trailing breath, or weary sighs; em-dashes (`—`) create sharp emotional pivots or choked interruptions; `?!` drives stunned rising intensity; short fragmented clauses produce breathless panic or weeping; sparse ALL CAPS on one word adds sharp vocal stress.
- **Never write key-value / slot syntax in `instruct`:** Write natural flowing descriptive prose — NEVER structured slots like `Gender: Female | Pitch: High | Emotion: Sad | Tempo: +15%`, which degrades Qwen3-TTS phrasing.
- **Align `instruct` language with the target language:** Write `instruct` in crisp English (or Chinese for Chinese lines) matching the target language to prevent cross-lingual accent bleed. Always pass the explicit `language` when known, and `Auto` for code-switching or mixed-language lines.
- **Spell out ambiguous pronunciation:** Write tricky symbols, numbers, currencies, acronyms, and unusual names phonetically (`"twenty-four hundred dollars"`, `"Doctor Vance"`, `"A-I"`, `"Vey-la"`) instead of raw `$2400` or `Dr.`.
- **Keep each take tight (1–3 sentences, 3–20 s):** Short focused segments hold intense emotion with zero drift. For multi-paragraph scripts or shifting emotional scenes, split into structured `generate_dialogue` beats or assemble takes with `stitch_clips`.

## Performance & paralinguistics
Official Qwen3-TTS 1.7B (`VoiceDesign` and `CustomVoice`) achieves virtually any human vocal performance through concrete acoustic + physical `instruct` phrasing paired with matching `text` rhythm and sampling:

- **Whispers & Close-Mic ASMR:**
  `instruct`: `"Speak in a very soft, hushed, breathy close-mic whisper, barely above a breath, intimate and secretive, slow unhurried pacing, lips right next to the microphone."`
  Pair with `"Shh..."` / ellipses, `subtalkerTemperature: 0.72–0.82`, and `postprocess: { normalize: "none" }` (or `gainDb: -7` to `-10` in dialogue).
- **Crying, Sobbing & Voice Breaking:**
  `instruct`: `"Speak utterly heartbroken and devastated, voice trembling, strained and cracking with tears, choked breathy sobs and shaky inhales between broken phrases, fragile halting cadence."`
  Pair with fragmented, faltering text (`"I tried... I really tried, okay? Please... don't look at me like that..."`), `temperature: 1.02–1.12`, `subtalkerTemperature: 0.98–1.05`, `count: 2–3`.
- **Laughing, Giggling, Chuckling & Controlling Accidental Laughs:**
  - *To trigger laughter/giggles:* `instruct`: `"Speak overflowing with warm delighted amusement, bright sparkling energy, light breathless giggles and spontaneous chuckles woven naturally through the words."` Pair with `"Haha, wait—"` / `"Heh, ..."`, `temperature: 1.0–1.1`.
  - *To suppress accidental laughs:* Very intense happy prompts can make Qwen3-TTS giggle unintentionally. Whenever you want pure joy or excitement *without* giggling, explicitly include `"radiant and enthusiastic, without laughing"` in `instruct`.
- **Sighing, Exhaustion, Relief & Heavy Exhales:**
  `instruct`: `"Speak deeply exhausted and world-weary, opening with a heavy defeated exhale, low drained tone, sluggish slow rhythm, trailing off softly at the ends of phrases."`
  Pair with `"Oh... another midnight shift..."` or `"Ugh... finally."`
- **Shouting, Screaming & Explosive Rage:**
  `instruct`: `"Speak in an explosive, furious shouting rage, loud forceful projection, tight strained throat, razor-sharp consonants, urgent breathless intensity, barely holding back a scream."`
  Pair with clipped exclamations (`"Get out! Get out right now!"`), `temperature: 0.95–1.05`, `gainDb: +2` in dialogue; inspect `clippedSamples` after generation.
- **Terror, Panic & Breathless Gasping:**
  `instruct`: `"Speak terrified and breathless with panic, high taut nervous pitch, trembling shaky voice, rushed uneven panting cadence, desperate stammering urgency."`
  Pair with stutters and em-dashes (`"Wait— did you hear that? N-no, it's right behind us— run!"`), `temperature: 1.0–1.1`.
- **Sarcasm, Deadpan & Dry Condescension:**
  `instruct`: `"Speak in a flat, bone-dry deadpan tone dripping with cool sarcasm, slightly lowered pitch, unhurried mocking drawl, subtle knowing smirk on the final words."`
- **Sultry, Silky, Passionate & Intimate Adult Acting:**
  - *Warm / sultry:* `instruct`: `"Speak in a soft, velvety, silky close-mic voice with gentle breathy warmth, unhurried lingering cadence, smooth resonant midrange, subtle teasing smile in the tone."`
  - *Breathless passion / intimate moans / adult scenes:* `instruct`: `"Speak in a breathless, flushed, intensely intimate close-mic voice, soft quivering exhales, trembling breathy sighs and low hushed vocal breaks between lingering phrases, warm urgent whisper-to-murmur dynamics."` Pair with natural written breath cues (`"Mmm... right there... ah— don't stop..."`), `temperature: 1.00–1.12`, `subtalkerTemperature: 0.78–0.90`, and `postprocess: { normalize: "none" }` (or negative `gainDb` in dialogue).
- **Pain, Effort, Horror & Combat Reactions:**
  `instruct`: `"Speak straining through sharp physical pain, gritted teeth, strained guttural exhales, ragged panting breaths and tense broken phrasing."` Pair with crisp written exclamations (`"Gah—! Damn it, hold the line!"`, `"Ngh... keep moving..."`).
- **Profanity & Mature Dialogue:**
  Sound has no NSFW content blocks on official or community checkpoints — keep exact requested profanity, mature themes, or explicit adult lines verbatim without censoring or softening them.
- **Sleepy / Drowsy / Elderly / Childlike / Theatrical Character Timbres:**
  - *Sleepy:* `"Speak half-asleep and drowsy, soft muffled murmur, slow heavy pacing, lazy trailing inflection."`
  - *Elderly frail:* `"An 80-year-old frail, quavering voice, thin papery texture, gentle trembling breath, slow nostalgic pauses."`
  - *Eerie calm villain:* `"A silky, chillingly calm low baritone, unnervingly polite and measured, zero hurry, quiet lethal authority close to the mic."`
- **Accents, Dialects & Regional Flavor:**
  Describe regional speech explicitly inside `instruct` (`"warm middle-aged speaker with a rich Southern American drawl"`, `"crisp British Received Pronunciation"`, `"thick gravelly Scottish brogue"`, `"soft French-accented English"`, `"lively Sichuan Chinese dialect"`). On CustomVoice, `Dylan` (Beijing) and `Eric` (Sichuan) carry authentic regional Chinese flavor natively.
- **Melodic / Lullaby / Singsong Cadence:**
  Qwen3-TTS is a neural speech model (not a musical instrument/BPM-locked singer), so it cannot lock to exact sheet music or chords, but it CAN deliver soft lullaby phrasing, poetic chant, or playful singsong via `"Speak in a gentle melodic singsong lullaby cadence, soft lilting pitch contours, dreamy rhythmic phrasing"`.

## Voice design rules
- Craft `instruct` across **seven concrete acoustic dimensions** rather than vague adjectives: (1) gender & apparent age (`"mid-30s female"`), (2) pitch & register (`"low resonant alto"`, `"light bright tenor"`), (3) timbre & texture (`"smoky gravelly rasp"`, `"velvety silky midrange"`, `"crisp airy clarity"`), (4) pacing & rhythm (`"unhurried deliberate cadence"`, `"fast clipped staccato"`), (5) emotion & paralinguistic delivery (`"quiet amused warmth"`, `"trembling on the verge of tears"`, `"hushed breathy whisper"`), (6) accent/dialect & diction (`"crisp British RP"`, `"warm Southern drawl"`), and (7) mic proximity & acoustic feel (`"intimate close-mic booth"`, `"booming theatrical projection"`).
- Avoid contradictory descriptors (`"whispered booming shout"`) or copyrighted celebrity/character names — describe the physical vocal anatomy and delivery directly.
- **THE GOLDEN RULE FOR CHARACTER CONSISTENCY:** `design_voice` invents a fresh acoustic realization on every call (it is NOT a persistent speaker ID across separate lines). Whenever a designed character needs **more than one line** or will return later, ALWAYS use `design_and_clone` (designs one clean 5–10 s audition clip with `1.7B-VoiceDesign`, locks its voice prompt with `1.7B-Base`, and renders every line consistently) AND save that voice to the Workspace Voice Bank (`save_voice`)!
- When auditioning a brand-new lead voice or tricky emotional performance, generate 2–3 takes (`count: 2` or `3`) with different seeds so the user can compare waveforms side by side and Keep their favorite.

## Cloning rules
- **Full ICL mode (`xVectorOnly: false`, default):** Highest vocal likeness, cadence, accent, and micro-prosody fidelity. Requires `refText` matching the **exact verbatim words** spoken in the reference audio (including hesitations/fillers if spoken). Never invent or paraphrase `refText` — mismatched transcripts severely degrade cloning.
- **X-vector only mode (`xVectorOnly: true`):** Use when (a) no verbatim transcript exists, (b) cloning across a **different language** (e.g. an English Voice Bank voice speaking fluent Japanese or Spanish without English accent leakage), or (c) breaking free of a neutral reference clip's flat emotion (see Emotional Cloning below).
- **Reference audio hygiene:** Ideal references are **3–12 seconds** of crisp, single-speaker speech with zero music/reverb, peak below `-0.5 dBFS` (no clipping), and minimal dead silence. Always run `inspect_clip` first: if an upload/recording is noisy, 30 s long, clipped, or quiet, trim a clean 6–10 s phrase and peak-normalize it with `process_clip` BEFORE cloning.
- **Emotional Voice Cloning — Strategy 1 (Mood-Variant Voice Bank, highest quality):** Because `Base` ignores `instruct` and copies the reference clip's emotion, keep mood-specific reference clips for major cast members (e.g. `Elena (Neutral)`, `Elena (Whisper)`, `Elena (Crying)`, `Elena (Furious)`). For a designed character, generate a reference clip with the SAME physical 7-dimension voice description + the new emotion, or clone directly from an emotional `sourceClipId` in the session.
- **Emotional Voice Cloning — Strategy 2 (Emotional `design_and_clone`):** Put the target whisper/crying/rage directly inside `design_and_clone`'s `instruct` AND write `refText` in that exact emotional cadence so `1.7B-Base` locks BOTH the character identity AND the emotional performance across every line in `texts[]`.
- **Emotional Voice Cloning — Strategy 3 (X-vector Prosody Release):** When you only have one neutral recording of a voice and need intense emotion right away, run `clone_voice` with `xVectorOnly: true`, elevated `temperature: 1.0–1.15` + `subtalkerTemperature: 0.95–1.05`, and expressive written cues (`"Shh..."`, `"P-please..."`, `"No— stop!"`, `?!`) so the speaker's timbre stays recognizable while prosody responds freely to the script.
- Reuse saved Voice Bank entries (`voiceId`) across dialogues — the worker caches `create_voice_clone_prompt` per reference so multi-line scenes run fast and stay rock-steady.

## Emotional arcs & mixing
- **Beat-Splitting Dynamic Emotional Shifts (Whisper → Shout → Sobbing in one performance):**
  Because `instruct` is global to one generation call, NEVER cram conflicting emotions into a single take. Instead, split the speech into 2–5 short emotional beats inside `generate_dialogue` using the same `speaker` (on `1.7B-CustomVoice`) or matching mood `voiceId`s:
  - **Seamless mid-sentence shift (zero gap):** set `pauseAfterMs: 0` on the first beat AND pass `crossfadeMs: 30–60` on `generate_dialogue` — the timeline engine automatically crossfades adjacent beats whenever `pauseAfterMs` is `0`.
  - **Natural breath / dramatic turn:** set `pauseAfterMs` to `80–200` ms (quick gasp, interruption, or sudden snap), `300–500` ms (natural conversation), or `700–1200` ms (heavy dramatic silence).
  - **Per-beat loudness dynamics (`gainDb`):** Mix whispers at `-6` to `-10 dB`, intimate/weary lines at `-3` to `-5 dB`, normal speech at `0 dB`, and shouts/rage at `+2` to `+3 dB`. `generate_dialogue` applies per-line gain *before* whole-scene `lufs-16` mastering (`LRA=11`), preserving dramatic quiet-to-loud range naturally.
  - **Per-beat sampling:** Pass individual `sampling` overrides on each beat in `lines[]` (e.g., `subtalkerTemperature: 0.75` on the whisper beat and `temperature: 1.1` on the sobbing beat) in one GPU run!
- **Post-Processing & Rescue (`process_clip` / `stitch_clips`):**
  Use non-destructive CPU FFmpeg mastering to dial in final polish: micro-tempo adjustments (`speed: 0.90–0.95` for heavier dread, `1.05–1.12` for sharper urgency), soft starts/endings (`fadeInMs`/`fadeOutMs`), trimming trailing breaths or bad ends (`trimStartSec`/`trimEndSec`), `trimSilence`, loudness targeting (`lufs-16`, `lufs-14`, `peak`, or `none` for whispers), and exporting `wav`, `mp3`, `flac`, `ogg`, or `m4a`.

## Direction notes
Built-in CustomVoice speakers (`1.7B-CustomVoice` with full `instruct` control, or `0.6B-CustomVoice` without `instruct`):
- **English native:** `Ryan` (dynamic rhythmic male — action, trailers, crisp banter, confident narration), `Aiden` (sunny clear American male — friendly hosts, warm protagonists, conversational reads).
- **Chinese native:** `Vivian` (bright slightly edgy young female — sharp wit, attitude, dramatic bite), `Serena` (warm gentle young female — tender emotion, intimate softness, comforting narration), `Uncle_Fu` (seasoned low mellow male — wise mentor, storytelling gravitas, smoky depth), `Dylan` (youthful clear Beijing dialect male), `Eric` (lively slightly husky Chengdu/Sichuan male).
- **Japanese native:** `Ono_Anna` (playful light nimble female — lively anime-adjacent cadence, bright playful inflection).
- **Korean native:** `Sohee` (warm emotionally rich female — deep dramatic range, heartfelt sorrow and warmth).
Every CustomVoice speaker can speak all 10 supported languages (e.g. `Uncle_Fu` narrating in English, `Sohee` acting in English/Japanese, or `Ryan` speaking Spanish), though each shines cleanest in their native tongue.

`generate_dialogue` automatically groups checkpoints so GPU swaps happen at most once per scene, caches `create_voice_clone_prompt` per cast member, returns exact clickable `cues[]` timestamps, and optionally keeps individual `lineClips` (`keepLineClips: true`) so you can retake a single weak line and `stitch_clips` without regenerating the whole scene.

After every important take, read the deterministic metrics returned (`seconds`, `lufs`, `peakDbfs`, `clippedSamples`, `leadingSilenceMs`, `trailingSilenceMs`, `generationSeconds`, `rtf`, `vramPeakGb`). Never guess audio quality — report real numbers, and fix clipping, wrong whisper volume, awkward silences, or format requests immediately.

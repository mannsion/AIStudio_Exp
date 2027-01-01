/**
 * MiniMax Music 3 (ComfyUI's native nodes): a song from a caption and lyrics. The caption describes the music in three
 * sections (Global Metadata: genre, tempo, key, mood; Vocal Details; Arrangement), the lyrics carry the words and the song's
 * structure in section tags (`[intro]`, `[verse]`, `[chorus]`, `[bridge]`, `[outro]`: the only structural instructions the
 * model follows). `seconds` is the most it runs (the model may end the song earlier).
 */
export type MusicRequest = { caption: string; lyrics: string; seconds: number; seed: number }

/** How a song runs: the checkpoint (null: the engine's own) and the sampling (null: the engine's). */
export type MusicTuning = { model: string | null; steps: number | null; cfg: number | null }

/** What a song was made with: kept with it. */
export type MusicRecipe = { model: string; steps: number; cfg: number; sampler: string; scheduler: string; encoderCfg: number; topK: number; seconds: number }

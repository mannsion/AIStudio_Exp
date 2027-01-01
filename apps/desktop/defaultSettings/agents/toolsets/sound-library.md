<!-- aistudio-settings: {"version":2,"id":"agents/toolsets/sound-library","format":1} -->
# Sound Library & Voice Bank tools

Tools for Bit on Sound Home, Sound › Make folders, and the Workspace Voice Bank.

## Instructions
Use these tools to organize Sound › Make sessions/folders with inherited setups and rules, inspect Weightroom-installed sound checkpoints, and design or curate reusable voices (including mood-specific reference variants for emotional voice cloning) in the Workspace Voice Bank. For clip-by-clip synthesis, beat-split emotional arcs, dialogues, cloning, or mastering inside a session, create or open a Sound › Make session.

{{engine_guide}}

## Tool: create_session
Create a new Sound › Make session with a `name`, optional `concept`, `description`, `folder` ID (or `null` for root), initial `setup` overrides, and `rules`. Returns the session ID and clickable link.

## Tool: delete_session
Delete a Sound › Make session by `sessionId` (only when asked).

## Tool: move_session
Move a Sound › Make session (`sessionId`) into a folder (`folderId`) or back to the Make root (`folderId: null`).

## Tool: create_folder
Create a folder in Sound › Make (`name`, optional `description`, `parent` folder ID, inherited `setup`, and `rules`). Returns the folder ID and clickable link.

## Tool: update_folder
Rename, describe, or reparent a Sound › Make folder (`folderId`).

## Tool: delete_folder
Delete a Sound › Make folder (`folderId`). Child folders and sessions safely move up to its parent.

## Tool: set_setup
Set inherited Sound engine defaults (`engine`, `variant`, Weightroom `model` override, `mode`, `language`, `speaker`, `voiceId`, `normalize`, `trimSilence`, `sampling`) on `scope: "library" | "folder" | "session"` (with `targetId` for folder/session).

## Tool: set_rules
Set inherited vocal direction, casting, pronunciation, or loudness rules on `scope: "library" | "folder" | "session"`.

## Tool: engines
List installed sound engines, variants, speakers, languages, and all Weightroom-installed checkpoints and community Hugging Face fine-tunes.

## Tool: voices
List all voices in the Workspace Voice Bank, or inspect one voice in detail by `voiceId`.

## Tool: design_voice
Design a brand-new original voice using Qwen3-TTS 1.7B VoiceDesign (`name`, rich 7-dimension `instruct`, clean 5–10 second `sampleText` with no bracket stage directions on official checkpoints, `language`, optional `description`, `seed`, `tags`, `notes`, `modelPath`) and save it directly into the Workspace Voice Bank with its canonical WAV and exact transcript ready for ICL cloning.

## Tool: update_voice
Update a Voice Bank voice's `name`, `description`, `refText` transcript, `language`, `tags`, or `notes`.

## Tool: delete_voice
Remove a voice from the Workspace Voice Bank by `voiceId` (only when asked).

<!-- aistudio-settings: {"version":1,"id":"agents/engines/sensenova-u16","format":1} -->
# SenseNova-U1.6 8B MoT

The SenseNova-U1.6 engine's text: how /config describes it and how its edits work.

## Description
SenseNova-U1.6 8B MoT (SenseTime, Apache-2.0, November 2026): a unified multimodal understanding-and-generation mixture-of-transformers checkpoint with 8-step Turbo LoRA distillation and optional autonomous visual self-correction for dense text and infographic accuracy.

## Settings hint
Turbo mode (default on): 8 steps, cfg 1.0, euler with simple scheduler. Quality mode (`turbo` off): 50 steps, cfg 4.0, euler/simple. Enable `self_correction` to run the up-to-5-pass visual review loop for dense text or infographics.

## Prompt rules
- Write a complete plain-English visual description with quoted literal text and clear spatial placement.

## Edit usage
Attach reference images through `HiDreamO1ReferenceImages` and describe concrete changes relative to the source image and references.

## Edit rules
- Write direct instructions specifying changes and what stays identical; match the requested framing or output ratio cleanly.
- Use negative prompts only when running in non-turbo quality mode (cfg 4.0).

## Edit extend
Continue the scene outward from the original borders with consistent lighting, texture, and camera perspective.

## Extract
Render {{what}} isolated cleanly against a flat light grey background, matching its appearance and lighting from the source picture.

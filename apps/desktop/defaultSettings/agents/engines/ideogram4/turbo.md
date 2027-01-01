<!-- aistudio-settings: {"version":1,"id":"agents/engines/ideogram4/turbo","format":1} -->
# Ideogram 4 Turbo

The Turbo preset of Ideogram 4: the same JSON caption as the engine's own preset, sampled in 12 steps with mu 0.5, the fewest steps of its three presets. Its caption rules come from that preset.

## Short name
Turbo

## Extends
ideogram4

## Families
<!-- Empty: no model family picks this preset; a session's engine line does. -->

## Style
prose

## Sampling
<!-- V4_TURBO_12 upstream: 12 steps and mu 0.5, with std 1.75 and cfg 7 (the defaults). All four are stated because a child's Sampling block replaces its parent's. -->
- steps: 12
- cfg: 7
- mu: 0.5
- std: 1.75

## Rules
- {{inherited}}

## Prompt length
- min: 60
- max: 800
- note: a caption needs a summary, a style block, a background and at least one element, which is about 60 words; read up to 2048 tokens, with the JSON keys, boxes and hex codes sharing that cap, so 800 words of caption text leaves room

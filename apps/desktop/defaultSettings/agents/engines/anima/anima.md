<!-- aistudio-settings: {"version":4,"id":"agents/engines/anima/anima","format":1} -->
# Anima

How to prompt Anima: Danbooru-style tags, natural language or both, as the model card (circlestone-labs/Anima) describes them. The rules every Anima preset shares are in the engine's own document; this preset's tags, sampling and length are below.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
tags

## Quality tags
masterpiece, best quality, score_7

## Negative tags

## Sampling
- sampler: er_sde
- scheduler: simple
- cfg: 4.5
- steps: 30

## Rules
- Turbo is distilled: it runs at cfg 1 in 8 to 12 steps, where the negative prompt does nothing. The sampling above is for Aesthetic and Base.
- Rating is a choice, not a fixed quality tag: write `safe` when the workspace's adult content is off, and `explicit` with the act's own tags when it is on. Never leave `safe` in a prompt that asks for nudity or sex.
- The quality tags above are added to every prompt on their own. A sentence prompt can open with an artist tag, then describe the scene in at least two sentences: "@big chungus. An anime girl with medium-length blonde hair stands on a rooftop at night, holding an umbrella. Rain falls past the neon signs behind her."

## Example
newest, 1girl, solo, long silver hair, red eyes, black hooded cloak, leather armor, holding sword, standing, looking at viewer, full body, ruined castle, night, moonlight, dramatic lighting

## Prompt length
- min: 20
- max: 80

<!-- aistudio-settings: {"version":1,"id":"agents/engines/ideogram46/ideogram46","format":1} -->
# Ideogram 4.6 Dev

How to prompt Ideogram 4.6 Dev: write clear natural-language descriptions (or structured JSON when Magic Prompt is off). Qwen3-VL-8B expands plain briefs into Ideogram's structured JSON caption automatically when `magic_prompt` is enabled.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset. -->

## Style
prose

## Sampling
- steps: 12
- sampler: euler

## Rules
- Lead with the medium, subject, composition, and graphic or photographic treatment.
- Put exact rendered typography in double quotes, specifying font weight, placement, and colour.
- Describe every concrete element positively; Ideogram 4.6 runs without CFG so negative prompts do not apply.
- For multi-reference edits, state precisely which subject or style comes from each reference and keep unmentioned elements consistent.

## Example
Poster layout on a warm off-white paper stock, a vintage brass espresso machine centred above bold sans-serif headline "MORNING RITUAL" in deep forest green, thin border rules, soft editorial studio lighting.

## Prompt length
- min: 20
- max: 500
- note: concise briefs work cleanly with Magic Prompt enabled; longer descriptions work either way

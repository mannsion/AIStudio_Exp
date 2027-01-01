<!-- aistudio-settings: {"version":1,"id":"agents/engines/sensenova-u16/sensenova-u16","format":1} -->
# SenseNova-U1.6 8B MoT

How to prompt SenseNova-U1.6 8B MoT: plain continuous prose describing scene, subjects, camera, lighting, and exact quoted copy.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset. -->

## Style
prose

## Sampling
- sampler: euler
- scheduler: simple
- cfg: 1
- steps: 8

## Rules
- Open with medium and composition, then describe subject details, lighting, background, and quoted visible text.
- Keep visible text exact inside double quotes with clear contrast and placement.
- Write clear affirmative descriptions rather than quality buzzwords.

## Example
Editorial street photograph at dusk of a woman in an olive trench coat holding a ceramic takeaway cup in front of a softly lit corner bakery window reading "LUMEN BAKEHOUSE" in warm gold serif lettering on dark green wood, shallow depth of field.

## Prompt length
- min: 30
- max: 400
- note: works cleanly for short prompts and detailed infographic instructions alike

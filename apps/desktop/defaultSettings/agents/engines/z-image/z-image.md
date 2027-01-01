<!-- aistudio-settings: {"version":1,"id":"agents/engines/z-image/z-image","format":1} -->
# Z-Image

How to prompt Z-Image: one detailed paragraph of plain, factual prose, read by its Qwen3-4B text encoder. Turbo, the default, is distilled for 8 steps at guidance 0, so a negative prompt does nothing; the base model takes one at cfg 3 to 5.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Sampling
- sampler: res_multistep
- scheduler: simple
- cfg: 1
- steps: 8

## Rules
<!-- Sources, read 2026-10-19. Z-Image README (github.com/Tongyi-MAI/Z-Image): the Turbo example sets guidance to 0 for the Turbo models; the base model's recommended 28 to 50 steps at guidance 3.0 to 5.0, with negative prompts "strongly recommended"; bilingual English and Chinese text rendering. Z-Image technical report (arXiv 2511.22699): section 3.2 (captions in a plain, objective style, confined to what is visible in the image), section 4.8 (the Prompt Enhancer, a reasoning step AIStudio does not run), Appendix A (its prompts, run with the enhancer disabled: 166 to 373 words in English translation, each opening with the kind of picture and its framing). -->
- Write one paragraph of plain, factual prose that says only what the finished picture shows, in objective sentences, as the model's own training captions do.
- Open with the kind of picture and its framing ("a wide-angle landscape photo", "a mid-range phone selfie"), then each subject in detail: who or what, what each wears or holds, what it is doing and where it stands in the frame. Finish with the setting, the light and the mood or style.
- Name what is visible concretely: colours, materials, counts, and where things sit relative to each other.
- Put any text the picture must show in double quotes, exactly as written, and say where it appears. English and Chinese text both render.
- AIStudio sends the prompt as written and runs no prompt enhancer, so the detail belongs in the prompt itself.
- Turbo ignores negative prompts at cfg 1: describe what the picture shows instead of what it lacks.

## Example
A wide-angle photograph of a fishing harbour at low tide, taken from the stone quay in soft overcast light. A weathered wooden rowing boat with peeling blue paint lies on the wet sand in the left foreground, its oars laid across the bow. Three men in yellow waterproof jackets stand beside it, one coiling a green rope while the others look out to sea. Behind them a row of pastel houses with slate roofs climbs the hillside, and a red sign reading "Harbour Café" hangs above a door. The tide is out, leaving reflective pools across the sand and the grey water far away. The photograph is sharp from front to back, with a calm, quiet and slightly melancholy mood.

## Prompt length
- min: 30
- max: 400
- note: the report's long prompts run 165 to 375 words in English translation; a short prompt of a few phrases still renders, with less of the picture decided

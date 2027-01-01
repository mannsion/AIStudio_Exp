<!-- aistudio-settings: {"version":1,"id":"agents/engines/fibo2/fibo2","format":1} -->
# Fibo 2.0

How to prompt Fibo 2.0: plain prose, or Bria's structured JSON caption. It is read by Qwen3-VL-4B and trained on captions in that structure, so a prose paragraph written the way a caption reads works, and the JSON form gives the finest control of what is where. It draws at about 1 megapixel.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Sampling
- sampler: euler
- scheduler: simple
- cfg: 5
- steps: 30

## Rules
- Write the finished picture in the generative voice, in English. Never "this image shows", "we can see" or "is visible"; only quoted text keeps its own language.
- Plain prose: one paragraph that leads with the medium and style, then the scene, the light and the camera, then each subject with concrete colours, materials and state.
- Structured form (when the layout matters): one JSON object with `short_description` (the whole picture in a few sentences), `objects` (one entry per subject, each with a `description` and, where they apply, `location`, `appearance_details`, `texture`, `shape_and_color` and `relationship` to the others), then `background_setting`, `lighting`, `aesthetics`, `photographic_characteristics` and `style_medium`.
- Say where things are in words: frame-relative places ("in the upper left", "in the foreground", "centre of the frame", "to the right of the table"). Never write numeric boxes or coordinates.
- Keep every explicit subject, attribute, count, style cue and piece of wording. Decide everything left open as one concrete plan; never hedge or offer alternatives.
- Give every person in focus an observable profile: age range, skin tone, hair, expression and clothing.
- Be definite: no quality or mood judgements, no negations; state what is present.
- Transcribe wording that must appear inside double quotes, in its original language, with its typography and placement.
- Do not invent names, brands, logos or celebrities; keep the ones the user named.
- The model draws no adult content: write nothing sexual or nude.
- Leave the negative prompt empty (the null caption the model was trained with); at cfg 5 a negative names what to keep out.

## Example
A close-up photograph of a red fox standing in fresh snow at sunrise. The fox faces the camera with alert ears and amber eyes, its thick orange fur dusted with snowflakes. Soft golden light comes from the left, the background is a blurred line of snow-covered pine trees, shallow depth of field.

## Prompt length
- min: 60
- max: 300
- note: a caption of a few sentences; the structured form is longer

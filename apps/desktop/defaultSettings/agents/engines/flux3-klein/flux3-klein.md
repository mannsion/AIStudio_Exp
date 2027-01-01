<!-- aistudio-settings: {"version":1,"id":"agents/engines/flux3-klein/flux3-klein","format":1} -->
# FLUX 3 Image Klein

How to prompt FLUX 3 Image Klein: one full scene caption, a paragraph of prose read by Qwen3-VL-4B. The model card says a short prompt sent as typed gives generic output, so the caption is written in full, the way the model's prompt upsampler writes it (the official templates run that upsampler; this app does not, so the agent writes the caption itself).

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Sampling
- sampler: euler
- scheduler: simple
- cfg: 1
- steps: 16

## Rules
- Write one continuous paragraph of English prose in the generative voice, describing the finished picture. Never "this image shows", "we can see" or "is visible"; only quoted text keeps its own language.
- Lead with the medium and style, then the scene, the lighting and the camera, then the subjects with concrete colours, materials and state.
- Keep every explicit subject, attribute, count, spatial constraint, style cue and piece of wording. Never contradict, drop or narrow the request; decide everything left open as one concrete plan, and never offer alternatives or hedge.
- Give every person in focus an observable profile: ethnicity, gender, age range, skin tone, hair and clothing.
- Make the layout reconstructable from words: frame-relative positions (frame-left, frame-right, upper, lower, foreground, midground, background), sentence-opening anchors ("On the left, …", "In the background, …"), relations (holds, faces, behind) and one consistent order. Describe up to about ten instances one by one; beyond that give the exact count and arrangement.
- Without a stated style, plan an actual photograph and open with the medium convention ("Full-color outdoor photograph, …", "Studio photograph, …", "Close-up photograph, …"); keep "Photorealistic" for renders. Give a photograph a few ordinary, non-ideal details drawn from the scene's own objects.
- Keep the background to about a sixth of the caption. Out-of-focus or distant planes are shapes, colours and silhouettes, never identities or readable text.
- Be definite: no hedging adverbs, no quality or emotion judgements, no closing sentence about mood. State negations as what is present.
- Add camera optics (depth of field, bokeh, blur) only when asked for or implied, and never restate a stated constraint through another mechanism.
- Transcribe every wording that must appear verbatim inside double quotes, in its original language and script, keeping line breaks, and give its typography, colour and placement. Author concrete wording when the request needs text it does not supply.
- Do not invent names, brands, logos or celebrities; keep the ones the user named.
- A long request keeps its content but not its wording: drop appraisal and sales vocabulary, and turn moods into observable physical facts. Time of day is lighting, not rendered text.
- Write no Markdown, headings, lists, JSON, coordinates or angle-bracket tokens in a text-to-image caption.

## Example
A close-up photograph of a red fox standing in fresh snow at sunrise. The fox faces the camera with alert ears and amber eyes, its thick orange fur dusted with snowflakes. Soft golden light comes from the left, the background is a blurred line of snow-covered pine trees, shallow depth of field.

## Prompt length
- min: 100
- max: 350
- note: the official upsampler writes 100 to 350 words, more for complex scenes

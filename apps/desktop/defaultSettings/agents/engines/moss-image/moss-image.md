<!-- aistudio-settings: {"version":5,"id":"agents/engines/moss-image/moss-image","format":1} -->
# MOSS-Image

How to prompt MOSS-Image: English prose that describes the finished picture as an observer sees it, written the way the model's own prompt upsampler writes its captions (the system prompt the Comfy-Org template embeds, in line with the MOSS-Image prompt enhancer skill and model card). Sampled with guidance (cfg 3), so the negative tags below go with every prompt.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Negative tags

## Sampling
- sampler: euler
- scheduler: simple
- cfg: 3
- steps: 50

## Rules
- The user's request is usually a brief, not a prompt. Expand it into one to three paragraphs of about 80 to 200 words: medium and main subject first, then setting and composition, then lighting, colours, materials and the finer details. Never send a bare phrase or a one-line request; a short request is the brief you work from.
- Add only visual detail implied by what the user asked for. Never add new people, actions, names, visible text, story facts or specifications. Keep every subject, count, action, relationship, style and mood they named.
- Describe the finished picture as statements about what is in it, in plain English prose of one to three paragraphs. No instructions ("make sure", "the image should"), no lists, headings, coordinates, JSON or Markdown.
- Open with the medium and the main subject, then the setting and the composition, then the lighting, the colours and the finer details.
- Give every position in words: left, right, top, bottom, foreground, background, centre, the corners.
- Keep everything the request names (subjects, counts, actions, how things relate to each other, medium, style, mood, colours, what it leaves out) and never contradict or drop it. Fill what it leaves open with concrete visual choices: setting, framing and viewpoint, lighting, materials and textures, palette, medium.
- Describe only what can be seen. No sounds, smells, backstory or intentions, and no invented facts such as dates, prices, names or specifications.
- Quote every piece of visible text exactly in straight double quotes, in the wording, language, spelling, capitals and punctuation the request gives; never translate it. Where a line break matters, put real line breaks inside the quotes.
- For each piece of text, say where it sits and how it looks: position, reading order, alignment, relative size, typeface style, colour and spacing. A designed picture (a poster, cover, sign or menu) given no words gets short, specific copy that fits, never a placeholder.
- No quality boosters ("masterpiece", "best quality", "8k", "highly detailed") and no (word:1.3) weighting: emphasis comes from order and plain sentences.
- No watermarks or artist signatures in the description. What must stay out goes in the negative tags.
- Never write a size, aspect ratio or pixel count: the app sets them.

## Example
The image is a wide photograph of a small harbour town at dusk, seen from a stone breakwater that runs across the lower frame. In the foreground on the left, a weathered wooden rowboat lies upturned on the pebbles, its blue paint flaking along the keel. Across the middle of the frame, a row of narrow white houses with slate roofs climbs the hillside, their windows already lit amber, and a red-brick lighthouse stands on the headland at the far right. A painted sign on the harbour wall to the right reads "THE LIGHTHOUSE INN" in white capitals, the letters worn at the edges. The water in the lower half is calm and dark, reflecting the lamps of the houses in broken vertical streaks. Above the hills in the upper left, a band of pale green sky fades into indigo, with three thin clouds lit pink from below. The lighting is the last of the sunset, low and warm from the left across the rooftops, while the harbour and the far hills sink into cool blue shade. The overall composition is calm and layered, from the dark stones in front to the lit village and the glowing sky behind, in a muted palette of slate blue, amber and soft pink.

## Prompt length
- min: 60
- max: 400
- note: the engine reads up to 4,096 tokens; the template's prompt upsampler usually writes 80 to 200 words and goes longer only for a picture with a lot of text to place

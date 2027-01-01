<!-- aistudio-settings: {"version":1,"id":"agents/engines/ideogram4/ideogram4","format":1} -->
# Ideogram 4

How to prompt Ideogram 4: one JSON caption, the only form it was trained on. It holds a high-level description, an optional style block and a composition: the background, then each element with its box, its text or description and its colours. Plain text does not work with it. AIStudio sends the caption as written and runs no magic prompt, so the caption itself carries all the detail. Quality and Turbo are its other presets: the same caption, with other steps and schedule values.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Sampling
<!-- Default: the values the workflow declares (V4_DEFAULT_20 upstream). Each preset states all four, since a child's Sampling block replaces its parent's. The workflow fixes the sampler and the scheduler, so neither is named here. -->
- steps: 20
- cfg: 7
- mu: 0.0
- std: 1.75

## Rules
<!-- Sources, read 2026-10-19. Ideogram 4 prompting guide (github.com/ideogram-oss/ideogram4, docs/prompting.md): the caption schema and its key orders, the bbox convention, the palette limits, the non-ASCII note and the plain-text warning. Plan section 4.6 for the unconditional twin and the 2048-token cap; src/ideogram4/sampler_configs.py in that repo for the three presets' steps, mu and std. -->
- The prompt is one JSON caption object, not a paragraph: plain-text prompts do not work with this model and likely trigger its safety warning.
- Put the three top-level keys in this order: `high_level_description` (one or two sentences that sum up the whole picture, always written), `style_description` (optional, but written for every picture), then `compositional_deconstruction` (required).
- In `style_description`, `aesthetics`, `lighting` and `medium` are required, with exactly one of `photo` (for a photograph, with `medium` "photograph") or `art_style` (for anything else, such as "illustration", "3d_render" or "graphic_design"). Key order is strict: a photograph runs aesthetics, lighting, photo, medium, color_palette; anything else runs aesthetics, lighting, medium, art_style, color_palette. The optional color_palette is always last.
- `compositional_deconstruction` holds `background` (the environment) before `elements`. Each element has a `type`: "obj" for a subject or object, or "text" for words the picture must show. Key order: an obj runs `type`, `bbox`, `desc`, `color_palette`; a text element runs `type`, `bbox`, `text`, `desc`, `color_palette`. Every element has a `desc`; `bbox` and `color_palette` are optional.
- `bbox` is `[y_min, x_min, y_max, x_max]`: whole numbers from 0 to 1000 from the top-left corner. Give one where a thing's place in the frame matters; leave it out otherwise.
- Words the picture must show go in a "text" element: `text` holds the exact characters, and `desc` says where they sit and how they look.
- Colours are uppercase `#RRGGBB` (`#1B1B2F`, never `#1b1b2f` or `#fff`): up to 16 in `style_description.color_palette` for the whole picture, including the background and shadows, and up to 5 in an element's `color_palette`.
- Write non-ASCII characters as themselves, not as \u escapes.
- There is no negative prompt: the unconditional twin supplies the negative pass, so describe what the picture shows, not what it lacks.

## Example
{"high_level_description":"A flat graphic poster for a bakery: a large headline and a small line of text over a warm cream background, with one round loaf in the upper middle.","style_description":{"aesthetics":"minimal, warm, hand-made","lighting":"even, flat light with no shadows","medium":"graphic_design","art_style":"flat vector illustration, bold sans-serif type, generous margins","color_palette":["#F6EBD9","#C8553D","#2F4858","#FFFFFF"]},"compositional_deconstruction":{"background":"A solid warm cream surface with a thin rust border inset from the edges.","elements":[{"type":"obj","bbox":[120,250,520,750],"desc":"A round loaf of brown sourdough with a scored top, set on a small rust plate.","color_palette":["#B5651D","#F6EBD9"]},{"type":"text","bbox":[560,120,700,880],"text":"SOURDOUGH DAILY","desc":"Large bold dark slate sans-serif capitals across the lower middle, centred.","color_palette":["#2F4858"]},{"type":"text","bbox":[740,300,800,700],"text":"Baked fresh at six every morning","desc":"Small rust sans-serif line beneath the headline."}]}}

## Prompt length
- min: 60
- max: 800
- note: a caption needs a summary, a style block, a background and at least one element, which is about 60 words; read up to 2048 tokens, with the JSON keys, boxes and hex codes sharing that cap, so 800 words of caption text leaves room

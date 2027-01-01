<!-- aistudio-settings: {"version":1,"id":"agents/engines/anima","format":1} -->
# Anima

The Anima engine's text (CircleStone Labs' and Comfy Org's anime model): how /config describes it, the prompt rules every Anima preset shares, and how its img2img edits work. Its own preset, in `anima/anima.md`, holds the tags, sampling and prompt length.

## Description
Anima (CircleStone Labs and Comfy Org, a 2B model derived from Cosmos-Predict2): anime concepts, characters and styles, and other non-photographic illustration; it does not do realism. Danbooru-style tags, natural language or both, with a negative prompt. Edits re-draw the image (img2img). Licence: the weights are non-commercial (a commercial licence comes from the author); the images they make are free to use. Built on NVIDIA Cosmos.

## Settings hint
About 30 steps at cfg 4.5 with er_sde and simple (Anima Aesthetic, the default). Turbo is distilled: cfg 1 in 8 to 12 steps.

## Prompt rules
<!-- Added last, to every Anima preset. -->
- Use tags, natural language or both, in any order. Natural language needs at least two sentences; an extremely short prompt gives unexpected results and may bring content nobody asked for.
- Name a character, then describe their basic appearance. With several characters, describe each one: a list of names alone confuses the model.
- Use standard English capitalisation for character and series names.
- Realism is not its strength: ask for illustration, anime or painting, not a photograph.
- Text in the image is unreliable: single words and sometimes short phrases work; lengthy text does not.
- Never contradict yourself. Changing a trait means changing every part of the prompt that mentions it.

## Tag prompt rules
<!-- Added after the own rules of presets whose Style is tags (Anima). -->
- Write the tags comma-separated and lowercase, with spaces instead of underscores ("long hair", not "long_hair"); only score tags keep their underscore.
- Order them by group: year, meta and safety tags; then the subject count (1girl, 1boy, solo); character; series; artist; general tags. The quality tags come first on their own. The order within a group is free.
- An artist name takes an @ in front ("@big chungus"): without it the artist has very little effect.
- Weights work but need higher values than for SDXL (1.1 to 1.4 there): "(chibi:2)".
- Escape parentheses that belong to a tag: "pokemon \(creature\)".
- Where Danbooru and Gelbooru spell a tag differently, use the Gelbooru spelling.
- The model was trained with tag dropout, so list the tags that matter rather than every tag that is relevant.
- Put what must not appear in the negative prompt as tags ("hat, glasses"); never write "no …" in the prompt.

## Edit usage
Edits re-draw the image from a complete prompt describing the result (img2img); they do not follow instructions. Start from the image's own prompt (its record shows it), change the tags or sentences, and choose denoise by how much may change.

## Edit rules
- Write the full prompt for the result, every tag or sentence the image should have, not an instruction ("remove the hat"): leave out what should go and add it to the negative prompt.
- denoise 0.25–0.4: colours, small details and cleanup; composition and pose stay. 0.45–0.6: clothing, hair, expression or lighting change; the layout stays. 0.65–0.85: pose and larger elements may change and the composition loosens. For more than that, generate a new image.
- The result keeps the source image's size. A new shape is cropped from the source: this engine cannot extend a picture.
- There are no instruction edits, frame-locked edits or reference images with this engine.

## Edit extend

## Extract

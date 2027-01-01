<!-- aistudio-settings: {"version":11,"id":"agents/engines/sdxl","format":1} -->
# SDXL

The SDXL engine's text (Illustrious, NoobAI, Pony, bigASP and plain SDXL checkpoints): how /config describes it, the prompt rules every SDXL preset shares, and how its img2img edits work. Each checkpoint family has its own preset (SDXL › …), picked from weightroom's family of the chosen checkpoint.

## Description
SDXL checkpoints (Illustrious, NoobAI, Pony, bigASP, plain SDXL): tag prompts with negative prompts; edits re-draw the image (img2img).

## Settings hint
SDXL varies a lot between seeds. About 25–30 steps is enough (bigASP v2 wants 40); sampler, guidance and clip skip follow the checkpoint's family.

## Tag prompt rules
<!-- Added after the own rules of presets whose Style is tags (Illustrious, NoobAI, Pony, bigASP). The syntax is ComfyUI's prompt parser: (x:w) weights, nesting and \( \) escapes; there is no [x] down-weighting in ComfyUI. BREAK is the app's: a prompt or negative holding it goes through Impact Pack's wildcard encoder, which encodes each chunk on its own and joins them, as A1111 does (ComfyUI's own encoder reads BREAK as a word). -->
- Write the prompt as comma-separated Danbooru tags (underscores or spaces both read), plain English phrases where no tag fits. Most important first: the encoder reads 75-token chunks and early tags weigh most. About 20–45 tags; past that the tail is nearly ignored.
- Weights are the exception, not the method: a plain tag prompt is what these models are trained on. "(tag:1.2)" multiplies one tag's pull; use it on one or two tags at most, 1.1–1.3, when a plain prompt missed the same thing twice; "(tag:0.7)" fades one that takes over. Above 1.4 distorts and bleeds. Plain parentheses "(tag)" are ×1.1 and nest; write the number instead. Square brackets do nothing in ComfyUI, so never use them.
- A colour or material belongs to its noun in one tag ("red dress"); split by a comma ("red, dress") it bleeds onto anything. When a group of tags does need a weight, weight the group once: "(red dress, lace trim:1.1)".
- Escape parentheses that are part of a tag: "pokemon \(creature\)", "jacket \(clothing\)"; otherwise the parser reads them as weights.
- "BREAK" (on its own, between commas) ends a 75-token chunk and starts a fresh one: use it to separate the subject from the scene, or one character's tags from another's, so attributes stop crossing over ("1girl, red hair, blue dress BREAK 1boy, black hair, suit"). A prompt with BREAK is read as wildcard text too: never write braces { } or <lora:…> in it.
- One concept per tag; use the tag the booru uses, not a sentence ("looking at viewer", "from below", "cowboy shot"). Count tags first (1girl, 1boy, 2girls, solo, no humans); "solo" keeps one person in frame. Framing and camera tags decide the crop; without one the model picks.
- Textual inversions load as "embedding:name" (the installed name); artist and style tags go last and at low weight ("(by artist:0.8)").
- The negative prompt takes the same tags and weights: "(extra fingers:1.3)". Put what must not appear there; never write "no …" in the prompt.
- Adult content: it is tags too (nude, nipples, pussy, penis, sex, the position's tag, cum); say the act with its booru tag, not a sentence. For any character.

## Phrase prompt rules
<!-- Added after the own rules of presets whose Style is phrases. -->
- (phrase:1.2) weighting works; use it sparingly (1.1–1.4) for something the image keeps missing.
- Put what must not appear in the negative prompt ("hat, glasses"); never write "no …" in the prompt.

## Prompt rules
<!-- Added last, to every SDXL preset. -->
- Never contradict yourself. Changing a trait means changing every part of the prompt that mentions it.
- Text in the image is unreliable; avoid asking for words.

## Edit usage
Edits re-draw the image from a complete prompt describing the result (img2img); they do not follow instructions. Start from the image's own prompt (its record shows it), change the tags, and choose denoise by how much may change.

## Edit rules
- Write the full prompt for the result, every tag the image should have, not an instruction ("remove the hat"): leave out what should go and add it to the negative prompt.
- denoise 0.25–0.4: colours, small details and cleanup; composition and pose stay. 0.45–0.6: clothing, hair, expression or lighting change; the layout stays. 0.65–0.85: pose and larger elements may change and the composition loosens. For more than that, generate a new image.
- The result keeps the source image's size. There are no instruction edits, frame-locked edits or reference images with this engine.

<!-- aistudio-settings: {"version":10,"id":"agents/engines/sdxl/illustrious","format":1} -->
# Illustrious XL

Illustrious-family checkpoints: Danbooru tags with Illustrious quality tags.

## Short name
Illustrious

## Extends
sdxl

## Families
illustrious

## Quality tags
masterpiece, best quality, amazing quality, very aesthetic, absurdres

## Negative tags

## Sampling
- sampler: euler_ancestral
- scheduler: normal
- cfg: 5
- clip_layer: -2

## Rules
- Danbooru tags, underscores or spaces ("long_hair" and "long hair" both read); a short plain-English phrase is fine where no tag covers it ("holding a chipped mug"). Illustrious knows the booru vocabulary: a tag it has beats a paraphrase, and quality words it never saw ("highly detailed", "sharp focus", "8k", "zoomed out", "from head to feet") are noise.
- Order, always: count and subject first (1girl, solo), then character or series name, hair (length, colour, style), eyes, skin and build, clothing, pose, one expression, framing, background, lighting. Never framing or body-part tags before the subject.
- Keep a person in frame with the size, not with tags: a standing or full-body person is a portrait image (832×1216 or 896×1152), a face or bust 1024×1024 or 896×1152, a wide scene 1216×832. A full-body figure on a square is cut at the head or feet whatever the tags say. Then one framing tag: "full body" (with "standing"), "cowboy shot", "upper body" or "portrait". Do not add "wide shot", "feet" or "toes" to get a whole body: "feet, toes" aim the picture at the feet.
- Weights and groups are fine in moderation: "(tag:1.2)" or a group "(red dress, lace trim:1.2)" for what matters most, "(tag:0.7)" to fade. Keep it to a few tags and under 1.4; weighting half the prompt flattens and burns it, and quality, framing and background tags are never weighted.
- An object that must come out exactly (a chastity belt, a harness, armour): its tag with the clothing at (tag:1.1–1.2), its material in the same tag ("steel chastity belt"), and right after it the tags of its parts the booru has (padlock, keyhole, crotch plate, o-ring, metal); then BREAK, so the pose, the scene and other clothing start a chunk of their own and do not melt into it. With nothing else covering that part, put what it could turn into in the negative (panties, underwear, thong, bikini bottom). More tags or higher weights do not fix its exact shape; they bleed it onto skin and clothes.
- One expression tag, one pose tag. "blush, heavy breathing, parted lips, ahegao" stacked is a different picture than meant.
- "realistic, photorealistic" only on a realistic checkpoint (the model page says); on an anime or illustration checkpoint they fight the model and smear it. Say the medium with the checkpoint's own tags, or not at all.
- Never write "camera" in a prompt: it draws a camera. View and angle are tags: "from above", "from below", "from side", "from behind", "dutch angle", "looking at viewer", "looking away". No "camera angle", "low camera", "shot from".
- Rating tags steer content: "general", "sensitive", "questionable", "explicit", one of them early. With adult content on, "explicit" plus the act's booru tags; without it the model dresses people.
- Negative prompt: the preset's tags are already sent; add only what showed up wrong, as booru tags ("hat", "extra arms"). Not "out of frame", "duplicate", "unrealistic", "deformed", "bad proportions": SD1.5 habits that do nothing here and crowd the negative, which weakens it.
- Two or more people: "2girls" (or "1girl, 1boy") first, then each person's tags after a BREAK, with their count tag again, so features stay with the right person.
- Backgrounds and light are tags: "simple background, grey background" for a clean reference; "indoors, bedroom, bed, window, night" for a scene; "soft lighting", "backlighting", "rim light".
- Artist and style tags only when the user asks: one or two, last, at 0.8.

## Example
1girl, solo, long silver hair, red eyes, pale skin, slim, black hooded cloak, leather armor, holding sword, standing, serious, full body, looking at viewer, ruined castle, night, moonlight — at 832×1216

<!-- aistudio-settings: {"version":7,"id":"agents/engines/qwen-image/qwen-image","format":1} -->
# Qwen-Image 2.1

How to prompt Qwen-Image 2.1 for a picture made from words: the observer's description its official text-to-image prompt enhancer writes (Qwen's `prompt_rewrite/prompts/system_prompt_t2i.txt`, the system prompt of the Comfy-Org `image_qwen_image_2_1_t2i` template). Sampled without guidance (cfg 1), so negative prompts do nothing. Edits and pictures made from other pictures follow the engine's Edit rules instead.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
prose

## Rules
- Describe the finished image as an observer looking at it: present tense, third person, declarative sentences, one English paragraph. Never instruct ("create", "make sure", "the image should").
- Open with one sentence of about twenty words that names the medium, the style, the subject and the background or palette: "The image is a wide cinematic photograph of …, set against …". The medium noun (photograph, illustration, scene, portrait, close-up, poster) is never left out; the style word (realistic, cinematic, watercolour, 3D-rendered) is said here once.
- Before writing, place every element: each thing that appears gets a position in the frame (upper-left, across the top, on the far right, in the lower third, in the centre, in front of, behind, tucked into a corner). Use eight to fourteen positional phrases that reach the corners, the edges and the centre, and open about a third of your sentences on the position ("On the right side of the frame, …", "Across the lower third, …").
- Walk the frame in order. A frame of several regions: the background and the surface things stand on right after the opening sentence, then the top band, then the left, the centre and the right of the body, then the bottom band. One subject filling the frame: the background and how it falls off, the pose and where the subject sits in the frame, the head and face, the body and each garment or surface, what it holds or touches, what is left at the edges.
- Give the light its own sentence ("The lighting is …"): its source, direction and quality, and the shadows and highlights it leaves.
- Close with exactly one sentence that steps back, "The overall composition …", covering balance, palette, style and mood. Write no second summary after it.
- Write as much as the picture needs, up to the engine's cap: a short request means you decide most of the frame, never that you write less. The official enhancer writes about twenty sentences and four to five hundred words; a picture with more to place may take more.
- Hedge what the request did not fix, as an observer would: "appears to be", "likely", "a notebook or a tablet". Be flatly definite only about what was asked for.
- Name colours with a modifier (deep navy, weathered brass, pale cream, blue-grey) and give materials and surfaces (brushed steel, wet slate, coarse wool, frosted glass, scuffs, condensation).
- Enumerate, never summarise: say what each thing is ("three gulls", not "some birds"). Counts are words; something partly hidden is said to be, with its visible part described.
- People are their observable surface: build, posture, where they look, expression, hair, skin tone, each garment with its colour and material. Age is a life stage or a decade (a child, elderly, in his seventies), never a number of years. A face turned away or cropped is said to be so.
- Objects by their class, not a brand. Camera and design words are welcome: low angle, close-up, wide shot, shallow depth of field, backlit, bokeh, negative space.
- Everything holds together physically: shadows fall away from the light, reflections match what faces them, scale is consistent between neighbours, and every thing is where it really is (a lighthouse's great lens sits in the glass lamp room at the top of the tower, never on its stair).
- No quality boosters (masterpiece, 8K, highly detailed, award-winning) and no weighting syntax: emphasis comes from order and plain sentences. Negative prompts are ignored: describe what is in the frame.
- Text meant to be read: the exact characters in straight double quotes, in their own script, with position, weight, colour, case and relative size ("a bold white headline across the top reads "NIGHT LIGHT""). Text not meant to be read is blurred, indistinct or too small to read; a picture with no text invents none.
- Never write an aspect ratio, a resolution or a pixel count into the prompt: the size is set by the app.

## Example
The image is a wide cinematic photograph of an elderly lighthouse keeper climbing a spiral iron stair inside a whitewashed stone tower at night, lit by the lantern he carries. The background is a curved wall of rough whitewashed brick that appears damp, streaked with grey water stains where rain has seeped through the mortar. In the upper-left corner, a small deep-set window with four panes shows a blue-black storm sky, its glass beaded with rain. Across the centre of the frame, the black wrought-iron stair spirals upward from the lower left, each grated step worn to a dull sheen, its thin railing curving around the column in a tight helix. The keeper stands on the fourth step in the lower centre, his body turned three-quarters to the right as he climbs, his left hand gripping the railing. He is a lean elderly man, likely in his seventies, with a short white beard, deep lines across a weathered red-tanned face and thick grey eyebrows drawn together in concentration. He wears a dark charcoal knit cap pulled low, a heavy navy wool peacoat with a raised collar, waxed olive oilskin trousers and tall black rubber boots wet at the toes. In his right hand, held at hip height, a dented brass hand lantern with a glass chimney burns with a small amber flame, throwing a warm pool of light across the nearest steps and the side of his coat. Above him, in the upper-right of the frame, the stair disappears into darkness toward a faint square of grey light where a hatch appears to stand open. On the far right edge, the railing's shadow stretches up the wall in long curved bars. Across the lower third, the bottom steps fall away into shadow, their edges catching only a thin rim of lantern light. The lighting is a single warm source from the lantern at the keeper's side, casting hard upward shadows across his face and the wall behind him, while cold blue moonlight from the small window rims the top of the railing. The overall composition is a low-angle, tightly framed vertical rise that leads the eye up the spiral toward the darkness above, in a muted blue-grey palette broken by the lantern's amber, with a quiet, effortful mood.

## Prompt length
- min: 300
- max: 800
- note: the engine reads 1,000 tokens of a prompt, about 800 words (Qwen-Image 2.0's technical report); its own prompt enhancer writes about twenty sentences and four to five hundred words

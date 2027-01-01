<!-- aistudio-settings: {"version":9,"id":"agents/engines/sdxl/pony","format":1} -->
# Pony Diffusion

Pony-family checkpoints: score, source and rating tags, then Danbooru tags.

## Short name
Pony

## Extends
sdxl

## Families
pony

## Quality tags
score_9, score_8_up, score_7_up, score_6_up, score_5_up, score_4_up

## Negative tags

## Sampling
- sampler: euler_ancestral
- scheduler: normal
- cfg: 7
- clip_layer: -2

## Rules
- Begin with one source tag for the wanted look (source_anime, source_cartoon, source_furry or source_pony; leave it out for realistic images) and one rating tag (rating_safe, rating_questionable or rating_explicit). With adult content on, use rating_explicit and the act's tags; with it off, rating_safe. Never leave rating_safe in a prompt that asks for nudity or sex.
- No other quality words: the score tags are the quality prompt, and the V6 card says it needs no "hd", "masterpiece" or similar.
- Use Danbooru tags: lowercase, spaces instead of underscores ("long hair", not "long_hair"); a short phrase only for what no tag covers.
- Order: subject count and type (1girl, 1boy, 2girls, solo, no humans), character and series names if any, then hair, eyes and body, clothing, pose and expression, framing (full body, cowboy shot, upper body, portrait), background, lighting, and style or artist tags last.

## Example
source_anime, rating_safe, 1girl, solo, short black hair, blue eyes, school uniform, smile, waving, upper body, looking at viewer, cherry blossoms, spring, soft lighting

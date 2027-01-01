<!-- aistudio-settings: {"version":2,"id":"agents/engines/ponyv7/ponyv7","format":1} -->
# Pony V7

How to prompt Pony V7: comma-separated special tags, a factual description and a stylistic description in plain words, then extra tags. The model reads natural sentences and tags alike; its model card gives this template as the default.

## Families
<!-- weightroom family ids whose models use this preset; empty for the engine's own preset (any model of the engine). -->

## Style
phrases

## Sampling
- sampler: euler
- scheduler: simple
- cfg: 3.5
- steps: 30

## Rules
<!-- Sources: purplesmartai/pony-v7-base model card, "Model prompting" and "Supported inference settings"; its example workflow (workflows/pony-v7-simple.png), which sends cfg 3.5 and an empty negative. -->
- Write the prompt in this order, comma-separated: special tags, factual description, stylistic description, additional tags.
- Special tags come first: score_X, style_cluster_<number> and source_X (the card), and rating_X. With adult content on, use rating_explicit and the act's tags; with it off, rating_safe. Never leave rating_safe in a prompt that asks for nudity or sex. They work more weakly than in Pony V6: score_9 does not reliably improve a prompt, so use them as a light hint, not as a quality switch.
- Factual description: one phrase for what the picture shows, before any style word: subject, count, pose, setting, colours. A known character is named as <species> <gender> <name> from <source>, for example "anthro bunny female Lola Bunny from Space Jam"; the model knows many popular and obscure characters.
- Stylistic description: the medium, the shot type, the lighting and the mood, in plain words.
- Additional tags last, a few, to boost what matters most; the card says tags may follow the main prompt.
- Where a tag would be vague, write a plain phrase instead: the model was trained on both captions and tags.
- No negative prompt by default: the card's workflows send an empty one. Describe what is in the frame instead of what is not.
- Text in the image is weak (the card warns of degraded text generation): avoid asking for words.

## Example
<!-- The example workflow's positive prompt, with its "hear head" typo corrected. -->
style_cluster_1610, score_9, rating_safe, portrait of anthro female unicorn with pink mane, white skin and blue eyes, she wears a gold crown on her head, black solid background

## Prompt length
- min: 8
- max: 120
- note: special tags, then a factual description, a stylistic description and extra tags (the card's order); 20–60 tags or a few sentences read best

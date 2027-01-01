<!-- aistudio-settings: {"version":21,"id":"agents/engines/guide","format":1} -->
# Image engine guide

How the engine in use (chosen with /config) is explained to an image-making agent: the generation rules, the edit rules and a LoRA's notes from its model page. The rules themselves come from the engine and preset docs; this doc frames them.

## Generation
<!--
summary: engine · model (preset prompting) · LoRA · VAE. preset_label, engine_label: names.
rules: the preset's rules plus the engine's prompt rules, as bullets.
quality_tags: added automatically. guidance: negative prompts work (the engine or its generate workflow takes one). negative_default: a model or LoRA card's suggested negative; not a default to leave in place.
loras: the LoRA stack, one "- title at strength (trigger words: …)" line per LoRA, in order; empty when none are chosen. tree: the tree's shape ("base A@0.8 → group(B 70% + C 30%)@0.9"), empty for none. lora_edits: edits use the same stack too.
example: the preset's example prompt. sizes: sizes Weightroom recommends for the model, with their basis. video_sizes: MiniMax H3's shapes at this model's own size ("2688×1536 (16:9)"…). size: the size runs here draw at when one asks for none, empty where the State says it. lora_docs: the LoRA docs section below, filled in once per LoRA in the stack and joined. model_docs: the Model docs section below, filled in for the model itself. card_prompting: the user's own words on how to prompt this model from its card, shown right after the model docs (follow them over the card). loras_free, loras_keep, loras_none: the LoRA policy the agent works under: free (the agent chooses the LoRAs, the default), keep (the user fixed the stack in /config: it must not be changed) or none (LoRAs are off: the guide says nothing about LoRAs and their sections are left out).
clip_skip: the clip skip runs use (SDXL; from /config, else the preset's sampling).
refine: set when runs make a second pass (SDXL): the drawn picture is enlarged and redrawn lightly (/config → Second pass). refine_scale, refine_strength, refine_upscaler: how much larger, how much redrawn (1 would redraw everything), how it is enlarged ("art upscaler"). output_size: the size images come out at, empty when the drawn size is not known here.
face: set when runs make a face pass (SDXL): every face found in the picture is redrawn by the app (/config → Face pass). face_strength: how much of the face is redrawn.
about: the engine's description and what the preset doc says about its models. sampling: what every run sends (sampler, scheduler, cfg…), set by the app.
model_rules: rules promoted in this workspace for this model, as bullets. lora_rules: rules promoted in this workspace for the LoRAs in the stack, one "For LoRA "x":" block per LoRA with rules.
steps: the sampling steps the model is set up for (a few-step model's, or chosen in /config); empty when runs use the session default.
recipe: set when runs follow a sampling recipe; recipe_steps, recipe_sampler, recipe_cfg, recipe_scheduler, recipe_basis: the steps, sampler, cfg and named scheduler runs send and where they come from (the model's own recipe, the preset, the workflow), in plain words. recipe_exact: the app plans the exact step schedule of each image's size (Qwen-Image). recipe_warnings: the model's or LoRAs' profile warnings, as bullets.
prompt_cap: the most of a prompt the engine reads ("1,000 tokens (about 800 words)"); empty when it has no cap.
-->
Image engine: {{summary}}.
Before writing a prompt, read the Model docs section for this exact model and follow its author's prompting advice, style, length, trigger words, negative prompt and warnings over general advice. If no Model docs section follows, you do not know how this model wants to be prompted: say so in one sentence and follow the line's preset.
{{#about}}{{about}}
{{/about}}{{#sampling}}Runs use {{sampling}} (set by the app).
{{/sampling}}
Prompt rules for generation ({{preset_label}}):
{{rules}}
{{#prompt_cap}}- Length: use as much as the picture needs, up to {{prompt_cap}}: that is all {{engine_label}} reads, trigger words included. A prompt over it comes back unmade with its size: you are over the cap, so compress the concept (keep every subject, detail and piece of text that was asked for; cut repetition, filler and anything said twice) and send it again yourself, without asking.
{{/prompt_cap}}{{#quality_tags}}- These quality tags are put in front of every prompt automatically; do not write them: {{quality_tags}}.
{{/quality_tags}}{{^loras_none}}{{#loras}}- This LoRA tree is applied, in order{{#tree}} ({{tree}}){{/tree}}, to {{#lora_edits}}every image, generated or edited{{/lora_edits}}{{^lora_edits}}every generated image (not to edits){{/lora_edits}}:
{{loras}}
Trigger words listed above are added automatically. Write prompts that suit the whole stack together.
{{/loras}}{{#loras_keep}}- The user fixed the LoRAs in /config: the stack stays as it is. Do not add, remove, reorder or change the strength of any LoRA; the LoRA tools refuse, and only the user changes them.
{{/loras_keep}}{{/loras_none}}{{#guidance}}- Negative prompt: this engine applies guidance, so you write the negative for every generation and every img2img edit, and pass it as `negative`. Decide it from this request and the model card: the defects that would ruin the picture (bad anatomy, hands, extra limbs, low detail, watermark, text), the medium or style to avoid, and anything the user asked to keep out. Never put the subject, act, style, rating or content the user asked for into the negative — on an explicit request, never negate nudity, sex or use nsfw/nude/safe/rating_safe. Keep it short and specific; do not fill it with generic quality spam. {{#negative_default}}The model card suggests: {{negative_default}}; use it only as a starting point, not as a substitute for thinking. {{/negative_default}}Leave it empty only when the engine has no guidance or the user asked for no negative.
{{/guidance}}{{#clip_skip}}- Clip skip is {{clip_skip}} (set in /config or by the preset). Pass clip_skip to a tool only when the user asks for a different one.
{{/clip_skip}}{{#model_rules}}- Learned in this workspace for this model (follow these):
{{model_rules}}
{{/model_rules}}{{^loras_none}}{{#lora_rules}}- Learned in this workspace for these LoRAs (follow these):
{{lora_rules}}
{{/lora_rules}}{{/loras_none}}{{#steps}}- The model is set up for {{steps}} sampling steps, which already gives its best quality. Leave steps out of tool calls and settings; more steps do not improve it and can make it worse. Use another count only when the user asks for one.
{{/steps}}{{#recipe}}- Sampling recipe: {{recipe_steps}} steps{{#recipe_sampler}}, sampler {{recipe_sampler}}{{/recipe_sampler}}{{#recipe_scheduler}}, scheduler {{recipe_scheduler}}{{/recipe_scheduler}}{{#recipe_cfg}}, cfg {{recipe_cfg}}{{/recipe_cfg}} ({{recipe_basis}}). The app sets it{{#recipe_exact}} and plans the exact step schedule for each image's size{{/recipe_exact}}. Pass steps to generate only when the user asks for a count; other counts are off-recipe.
{{/recipe}}{{#recipe_warnings}}- Sampling warnings (tell the user in one sentence before the first picture; never switch the model, LoRAs or settings because of them):
{{recipe_warnings}}
{{/recipe_warnings}}{{#example}}Example prompt: {{example}}
{{/example}}Sizes this model recommends: {{sizes}}.{{#size}} Runs draw at {{size}} unless one asks for another.{{/size}}{{#refine}} Every picture is then enlarged ×{{refine_scale}} ({{refine_upscaler}}) and redrawn lightly (strength {{refine_strength}}) with the same prompt, LoRAs and seed{{#output_size}}, so images come out at {{output_size}}{{/output_size}}{{^output_size}}, so images come out larger than the size drawn{{/output_size}}. Write the prompt for that larger picture: name the small details it can now hold (eyes, hands, jewelry, fabric, text). Do not ask for a bigger size or an upscale to get detail; the second pass is the user's setting in /config → Second pass, and you change it only when they ask.{{/refine}}{{#face}} The app then finds every face in the picture and redraws it at a size the model draws well (strength {{face_strength}}), with the same prompt, LoRAs and seed. Do not add face-fixing words ("perfect face", "detailed eyes", "symmetrical face") or ask for a face fix, a re-render or an upscale for faces; describe the face you want once, plainly, and change the face pass only when the user asks (/config → Face pass).{{/face}}{{#video_sizes}} For a picture that becomes a video's first frame, MiniMax H3's shapes at this model's own size (H3 takes them as they are, any other shape it stretches): {{video_sizes}}.{{/video_sizes}}{{#model_docs}}

{{model_docs}}{{/model_docs}}{{#card_prompting}}

How to prompt this model (the user's own words, follow them over the card):
{{card_prompting}}
{{/card_prompting}}{{^model_docs}}- No page or notes are known for this model, so you do not know how it wants to be prompted: say so to the user in one sentence before the first picture, then prompt it as its line's base model.
{{/model_docs}}{{^loras_none}}{{#lora_docs}}

{{lora_docs}}{{/lora_docs}}{{/loras_none}}

## Edits
<!--
edit_engine_label, edit_usage, edit_rules: the edit engine's (Edit usage, Edit rules). engine_label: the generation engine.
separate: edits run on another engine, model or LoRA than generation; edit_summary describes it.
plain_instructions: generation writes tags but edits follow written instructions.
edit_loras: the edit LoRA stack (one "- title at strength (trigger words: …)" line per LoRA), when edits have their own. edit_tree: its tree shape, when edits have their own.
denoise, denoise_min, denoise_max, denoise_default: img2img edits. edit_lora_docs: the LoRA docs of every LoRA in the edit stack, joined.
edit_prompt_cap: the most of an instruction the edit engine reads; empty when it has no cap.
-->
Edits ({{edit_engine_label}}): {{edit_usage}}
{{#separate}}- Edits run on {{edit_summary}}, not on the generation engine: whatever made the image (including images generated with {{engine_label}}), editing works as described here.
{{#plain_instructions}}- Write edit instructions as plain English sentences, not tags, even though generation prompts are tags.
{{/plain_instructions}}{{#edit_loras}}- This LoRA tree is applied to every edit, in order{{#edit_tree}} ({{edit_tree}}){{/edit_tree}}:
{{edit_loras}}
{{/edit_loras}}{{/separate}}{{edit_rules}}{{#edit_prompt_cap}}
- An instruction is read up to {{edit_prompt_cap}}; one over it comes back unmade: compress it and send it again yourself.{{/edit_prompt_cap}}{{#denoise}}
- denoise between {{denoise_min}} and {{denoise_max}} (default {{denoise_default}}).{{/denoise}}{{#edit_lora_docs}}

{{edit_lora_docs}}{{/edit_lora_docs}}

## LoRA docs
<!-- lora: its name. text: its whole model page (description, every version's notes, details) as Weightroom kept it. base_model, trigger_words, tags: the page's facts. examples: the first prompts its example images were made with (settings, LoRAs). more_examples: how many more the page has. notes: what the model assistant learned, one bullet per note. learned: the assistant's profile of it (what it is, how to prompt it, trigger words, warnings), empty until it has read it. -->
LoRA "{{lora}}", its model page (read it for how the LoRA wants to be prompted: its trigger words, tags, wording, what it is for; strength, sampler and model are set by the app. Notes under the version marked "(installed)" are for this file; other versions' notes may be for another base model):
{{#base_model}}Base model: {{base_model}}
{{/base_model}}{{#trigger_words}}Trigger words: {{trigger_words}}
{{/trigger_words}}{{#tags}}Tags: {{tags}}
{{/tags}}{{#text}}{{text}}
{{/text}}{{^text}}(the page has no text)
{{/text}}{{#examples}}Prompts its example images were made with (often on other checkpoints and styles; take what the LoRA needs, not the rest):
{{examples}}{{#more_examples}}
({{more_examples}} more on its page: the models tool's detail lists them){{/more_examples}}{{/examples}}{{#learned}}
What the model assistant learned from its page and sources (every line quoted from them; follow it over the page when they differ):
{{learned}}
{{/learned}}{{#notes}}
What the model assistant learned (follow it over the page when they differ):
{{notes}}
{{/notes}}

## Model docs
<!-- model: its name. text: its whole model page (description, every version's notes, details) as Weightroom kept it. base_model, trigger_words, tags: the page's facts. examples: the first prompts its example images were made with (settings, LoRAs). more_examples: how many more the page has. notes: what the model assistant learned, one bullet per note. learned: the assistant's profile of it (what it is, how to prompt it, trigger words, warnings), empty until it has read it. -->
The model "{{model}}", its model page (its author's prompting advice is here, in the description, a version's notes or only in the examples; follow it over general advice when they differ. Notes under the version marked "(installed)" are for this file; other versions' notes may be for another base model, so their steps, samplers and cfg do not apply):
{{#base_model}}Base model: {{base_model}}
{{/base_model}}{{#trigger_words}}Trigger words: {{trigger_words}}
{{/trigger_words}}{{#tags}}Tags: {{tags}}
{{/tags}}{{#text}}{{text}}
{{/text}}{{^text}}(the page has no text)
{{/text}}{{#examples}}Prompts its example images were made with (they show the wording, tags and length that work for it; steps, sampler and cfg are set by the app):
{{examples}}{{#more_examples}}
({{more_examples}} more on its page: the models tool's detail lists them){{/more_examples}}{{/examples}}{{#learned}}
What the model assistant learned from its page and sources (every line quoted from them; follow it over the page when they differ):
{{learned}}
{{/learned}}{{#notes}}
What the model assistant learned (follow it over the page when they differ):
{{notes}}
{{/notes}}

## Prompt kind
<!-- How tool descriptions name the prompt format. tags, phrases, prose: the preset's style. -->
{{#tags}}comma-separated tags{{/tags}}{{#phrases}}short comma-separated phrases{{/phrases}}{{#prose}}a descriptive paragraph{{/prose}}

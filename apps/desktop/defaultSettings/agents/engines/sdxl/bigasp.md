<!-- aistudio-settings: {"version":1,"id":"agents/engines/sdxl/bigasp","format":1} -->
# bigASP

bigASP v2: a photorealistic SDXL finetune that takes natural language, tags or both. v2.5 uses flow matching and has its own sampling, in the rules below.

## Short name
bigASP

## Extends
sdxl

## Families
<!-- Civitai files bigASP under SDXL 1.0 (model 502468; v2.0 is version 991916), so its family comes from the model by id: a Weightroom family bigasp under sdxl, overridden for that model. Not sdxl: the first family a preset names takes every SDXL checkpoint. v1.0 (version 558487) is on the same page and wants other settings. -->
bigasp

## Style
tags

## Sampling
<!-- The v2.0 card: DPM++ 2M SDE (or 3M SDE), Karras or Exponential, 40 steps, CFG 2.0 or 3.0 (2.5 here). Clip skip 1, as in base SDXL, which bigASP finetunes; the card names none. -->
- sampler: dpmpp_2m_sde
- scheduler: karras
- cfg: 2.5
- steps: 40
- clip_layer: -1

## Rules
<!-- Negative tags and the photograph rules come from sdxl. v2.5 is Civitai 1789765 (baseModel Other). -->
- {{inherited}}
- Natural-language sentences work as well as tags, and so does a mix of both. A score tag is optional; if one is used it goes first (score_7_up is the card's example).
- Schedule Karras or Exponential only: the card warns that the Normal schedule gives garbage outputs.
- bigASP v2.5 (flow matching, so the sampling above is v2's and does not apply to it): Euler with Beta (ModelSamplingSD3 shift 1) or Normal (shift 3–6); CFG 3–6; 28–50 steps, about 40; negative "low quality" alone; the quality word "high quality", not "masterpiece quality", which pulls it toward drawings.

## Example
score_7_up, photograph, a woman with short auburn hair and green eyes, long navy wool coat, standing on a rainy city street at night, neon reflections, cinematic lighting, shallow depth of field

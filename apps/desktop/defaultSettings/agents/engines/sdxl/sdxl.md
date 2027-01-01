<!-- aistudio-settings: {"version":7,"id":"agents/engines/sdxl/sdxl","format":1} -->
# SDXL

Any SDXL checkpoint without a more specific preset: plain SDXL also understands short natural phrases.

## Families
<!-- empty: the engine's own preset, for checkpoints of no family below -->

## Style
tags

## Negative tags

## Sampling
<!-- Clip skip belongs to the model, not the preset: a checkpoint's own recipe sets it (CyberRealistic XL's card says 1, HuslyoRealismXL's says 2). This clip_layer is only the default for a model that says nothing; the Weightroom recipe carries no clip skip yet. -->
- sampler: dpmpp_2m
- scheduler: karras
- cfg: 7
- clip_layer: -1

## Rules
- Tags and short concrete phrases both work ("a red-haired woman in a long wool coat"): subject first, then appearance and clothing, pose and expression, framing, setting, lighting, medium and style.
- For a photograph, say so and name the camera and light: a lens or focal length ("85mm portrait lens"), the light ("soft window light", "golden hour") and the depth of field ("shallow depth of field").
- Keep one medium: a photograph is not also a painting or an illustration; the negative tags keep those out.

## Example
photograph, woman, short auburn hair, green eyes, freckles, long navy wool coat, standing on a rainy city street at night, neon reflections, cinematic lighting, shallow depth of field

## Prompt length
- min: 8
- max: 60
- note: Early tags weigh most; about 20–45 tags read best

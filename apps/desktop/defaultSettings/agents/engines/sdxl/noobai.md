<!-- aistudio-settings: {"version":5,"id":"agents/engines/sdxl/noobai","format":1} -->
# NoobAI XL

NoobAI is trained on Illustrious with newer data; it also knows year tags ("newest") and e621 tags. Everything not listed here comes from Illustrious XL.

## Short name
NoobAI

## Extends
illustrious

## Families
noobai

## Quality tags
masterpiece, best quality, newest, absurdres, highres

## Negative tags

## Sampling
<!-- Eps models: Euler a at 28 steps (the NoobAI guide, Civitai article 8962); CFG 5, inside the 5–6 range and the guide's 3–5.5. NoobAI-XL is Civitai 833294; its v-pred models are in Rules. -->
- sampler: euler_ancestral
- scheduler: normal
- cfg: 5
- steps: 28
- clip_layer: -2

## Rules
- {{inherited}}
- V-pred models (Weightroom marks them v-pred) run Euler only, not Euler a, and never Karras: other samplers misbehave on them. Use CFG 4–5 and 28–35 steps; the app sets RescaleCFG to 0.2 for them. Eps models use the sampling above.

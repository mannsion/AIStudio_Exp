<!-- aistudio-settings: {"version":7,"id":"agents/toolsets/image-edit","format":1} -->
# Image edit tools

The edit agent's tools on an Image Edit board: find and look at stacks, queue edits, fills, resizes and enhancements on one or many stacks, curate versions, and watch the queue. One way to do each thing, one sentence and one example per tool.

## Instructions
<!-- images: set when the model takes pictures. -->
A board holds stacks, one per picture: an original and every version made from it. Name a stack by its id from the State or the images tool, a version by its id from history. Wherever a tool names a picture (`stacks`, `stack`, a reference's `stack`), a version's id works too and means that picture at that version: an edit, fill, resize or enhance starts from it ("edit the resized one" is edit(stacks=["<the resize's version id>"], …)), and look, pick, make_original, split and discard act on it. `version` and `from` also take "pick", "original" or "latest" (the newest finished version). Wherever a tool takes `stacks`, give a list of ids or selectors: "all", "dropped" (brought in from outside AIStudio), "library" (from another gallery), "split", "edited" (more than one version), "failed" (a version failed), "queued". One call covers many stacks; a call over more stacks than it takes is capped and says so.

Edits, fills, resizes and enhancements make new versions and never change the old ones. They run in a queue after the call returns, so the call answers at once with what it queued: reply then. The work keeps running after your turn; never wait on it. `from` says which version of each stack the work starts from: "pick" (default), "original" or a version id. `then` says what happens when a version finishes: "none" (default), "pick" (it becomes the stack's face), "original" (it becomes the original and the face) or "replace" (like original, and the old original is deleted). Leave `then` out unless the user asked for the results to become the face or the original.

How to write an edit instruction for Qwen-Image 2.1: lead with the operation in one plain English sentence, say the change strongly, then keep everything else with one short "Keep …" clause that names the picture's style ("Turn the jacket red. Keep the person, the pose, the background and the photo style unchanged."); describing what stays in detail makes it drift. Name viewpoints, never degrees: "Show the same cat seen from its left side, in left-side profile. Keep the cat, the background and the flat illustration style unchanged." Without the style in the keep clause an illustration turns into a photo. Several pictures in one edit are "image 1" (the picture) and "image 2" (the reference).

An enhancement is by default an improved version: a higher-resolution output kept apart from the stack's history. Improved versions are not editable (they cannot be a `from`, a reference or the pick; make_original turns one into an ordinary original), and when the picture itself is edited (edit, fill, resize, or an enhance with `then` "original" or "replace") the stack's improved versions are removed. history lists them apart from the versions; the State and images count them as "improved".

Sizes are text: "2048x2048" a box, "2x" a scale, "4096" the longest side, "same", and for edit and fill also a shape like "16:9". Resize and enhance fit a picture into a box of another shape with fit: "contain" (default, keeps the shape), "crop" (fills the box, centre crop) or "stretch".
{{#images}}You can see pictures: look shows a version's pixels. Look before changing a picture when the request depends on what it shows.{{/images}}{{^images}}This model cannot see pictures: work from names, sizes and what the user tells you, and say so when a request needs someone to look at a picture.{{/images}}

## Tool: images
Lists the board's stacks, newest first: id, name, where it came from, the pick's size, version counts, improved counts, queued and failed counts, and the pick and original version ids. Filter by origin or state (file, library, split, edited, queued, failed) or find by name. Use it to find stacks before acting on them, or to count them. Example: `images(filter="file", limit=20)`, `images(query="IMG_22")`

## Tool: history
Lists one stack's versions, and its improved versions apart under `improved`: id, parent, operation, label, status, size, original and pick marks, and the error of a failed one. Use it to find a version id before pick, make_original, discard, split or a `from`. Example: `history(stack="<id>")`

## Tool: look
Shows a stack's picture (its pick, or the version given) and returns its record. Use it to see what a picture shows before editing it or to judge a result. Example: `look(stack="<id>", version="<id>")`

## Tool: edit
Queues instruction edits with Qwen-Image 2.1 on one or many stacks. `instruction` is one edit; `instructions` is a list of up to {{shots_max}} different edits, one version each ("16 shots with the camera rotating around her" is 16 instructions, each with its own angle); `count` makes that many seed variations of each. Write each as a short imperative English sentence and name what must stay. `reference` gives another picture as image 2, `size` a new size or shape, `fit` how a new shape is taken (extend, crop, reframe), `seed` a fixed seed. `control` steers the edit with a ControlNet: `{type, picture, preprocess, strength, start, end}` where `type` is "pose", "depth", "canny" or "lineart", `picture` is `{}` (the picture being edited, the default) or `{stack, version}` (another picture), turned into the control image when `preprocess` is true (the default); or `{type: "pose", pose}` with OpenPose-style keypoints (`canvas_width`, `canvas_height`, `people[].pose_keypoints_2d`) instead of a picture; `strength` 0–2 (default 1), `start` and `end` the fraction of the steps it acts on (0–1). One call queues at most {{batch_max}} versions. Any improved versions of these stacks are removed when this is queued. Example: `edit(stacks=["<id>"], instructions=["Show the same woman seen from the front. Keep her, her outfit, the background and the photo style unchanged.", "Show the same woman seen from her left side, in left-side profile. Keep her, her outfit, the background and the photo style unchanged."])`

## Tool: fill
Queues a fill: the picture is placed in a new size or shape and the model fills the new space as the instruction says. Use it to extend a picture or change its aspect. The stack's improved versions are removed when this is queued. Example: `fill(stacks=["<id>"], size="16:9", instruction="Continue the street and sky on both sides")`

## Tool: resize
Queues a plain resize to a size, with no model. Use it to scale pictures down or up exactly. The stack's improved versions are removed when this is queued. Example: `resize(stacks=["all"], size="1024x1024", fit="crop")`

## Tool: enhance
Queues an enhancement: a model upscale to the size, then a light redraw of fine detail (strength 0 to 0.6, default {{strength}}; 0 is the upscale alone; the redraw is skipped on very large results). `prompt` says what to bring out. Use it to raise resolution and quality. The result is an improved version (kept apart, not editable, lost when the picture is edited); `then` "original" or "replace" makes it the editable picture instead, and `then` "pick" is refused. `upscaler` chooses the upscale model: "photo" (default) for photographs, "art" for illustrations, anime and renders; choose by looking at the picture or by what the user says. Large sizes get the detail redraw at a capped size and then a second upscale to the exact size. Example: `enhance(stacks=["dropped"], size="4096x4096", upscaler="art")`, `enhance(stacks=["dropped"], size="2048x2048", then="replace")`

## Tool: pick
Makes a version the stack's face in the gallery; an improved version cannot be picked. Example: `pick(stack="<id>", version="<id>")`

## Tool: make_original
Makes a version the stack's original (and its face); an improved version becomes an ordinary version this way, and the stack's other improved versions are removed. With replace, the old original is deleted and its other versions come from the new one. Example: `make_original(stack="<id>", version="<id>", replace=true)`

## Tool: discard
Throws versions out of a stack (queued and running ones are stopped first; the stack's improved versions go when the picture changes). The original cannot be discarded: make another version the original first. Use it only for versions the user asked to remove; to throw out everything but the originals (or the picks) of pictures, use prune. Example: `discard(stack="<id>", versions=["<id>"])`

## Tool: prune
Keeps only each picture's original (keep "original", the default) or its original and its pick (keep "pick") and throws every other version out, improved versions included. Work still queued or running stays, with the versions it starts from; the result says how many stayed. Use it when the user asks to delete all non-originals, keep only the originals, or throw out everything but the picks; a version the user wants kept as the picture becomes the original first (make_original). One call prunes at most {{batch_max}} pictures and says when to call again. Example: `prune(stacks=["all"])`, `prune(stacks=["edited"], keep="pick")`

## Tool: split
Copies a version into a stack of its own; the version stays where it was. Example: `split(stack="<id>", version="<id>")`

## Tool: delete_images
Deletes whole stacks with all their versions (their work is stopped first). Use it only when the user asked to delete those pictures. Example: `delete_images(stacks=["<id>"])`

## Tool: rename
Renames a stack. Example: `rename(stack="<id>", name="Front door")`

## Tool: queue
Shows the work queue (waiting, running, failed) at once; with stop it stops all queued and running work of the board. It never waits: the work keeps running after your turn. Example: `queue()`, `queue(stop=true)`

## Tool: models
Lists the installed Qwen-Image 2.1 models and the LoRAs that fit it, and the board's setup. Use it before setup. Example: `models()`

## Tool: setup
Sets the board's model and LoRAs for edits (names from models; model "default" clears it; loras replaces the whole list, an empty list clears it). Enhancing never uses the LoRAs. Example: `setup(loras=[{"name":"qwen/Detail.safetensors","strength":0.8}])`

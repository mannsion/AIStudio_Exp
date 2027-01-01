<!-- aistudio-settings: {"version":10,"id":"agents/toolsets/image-detail","format":1} -->
# Image detail tools

The Detail agent's tools on an Image › Edit › Detail session: look at the main picture and the references, name references, queue edits, moves, enhancements and resizes, curate versions, and watch the queue. One way to do each thing, one sentence and one example per tool.

## Instructions
<!-- images: set when the model takes pictures. -->
A session has one main picture and any number of named references. Every edit, move, enhance and resize makes a new version of the main picture and never changes the old ones: the main picture is the version work starts from. `from` on a tool names another version to start from: its id from the session tool, or "main" (default), "original", "latest" (the newest finished version) or "parent" (the main picture's parent). Name a reference by its name: {{name}} or just name.

References go into an instruction as {{name}}. The app numbers the references an instruction uses as image 2, image 3… in order of first mention; the main picture is image 1. A run takes at most {{references_max}} references. A tag that is not a reference of the session is refused with the list of references.

Edits and moves run in a queue after the call returns, so the call answers at once with what it queued and which reference went in as which image: reply then. The work keeps running after your turn; never wait on it.

How to write an edit instruction for Qwen-Image 2.1: lead with the operation in one plain English sentence that says exactly what goes where on which subject, then keep everything else with one short "Keep …" clause. "Put the hat from {{hat}} on the man on the left's head, matching the lighting and perspective of image 1. Keep his face, the other people, the background and the photo style unchanged." Point at people with what vision found (left to right: "the man on the left", "the woman in the red coat"). One change per edit, then look. keep_identity runs the consistency workflow that holds faces and identity: use it for changes around a person (clothes, background, light, expression), leave it off when the person themselves should change.

Moves are edits with more than words: a camera-angle, outfit or next-scene model, or a pose or layout drawn from a reference. They name a reference by its name, as the edit tool does; the reference goes in as image 2.

Sizes are text: "2048x2048" a box, "2x" a scale, "4096" the longest side, "same", and for edit also a shape like "16:9".
{{#images}}You can see pictures: look shows the main picture, a version or a reference with what vision found in it. Look before changing a picture when the request depends on what it shows, and after a change you want to judge.{{/images}}{{^images}}This model cannot see pictures: work from the State's descriptions, vision lists and names, and say so when a request needs someone to look at a picture.{{/images}}

## Tool: session
Reads the session: its name and description, the main picture, every version (id, parent, operation, label, state, size, main and original marks, errors, the references it used), the references (name, note, size), the queue and the setup. Use it to find a version id or to see what exists. Example: `session()`

## Tool: look
Shows a picture and returns its record with what vision found in it (people left to right, objects, with their boxes in pixels). `picture` is the main picture (default), a version (its id, "original", "latest", "parent") or a reference's name. Use it to see what the picture shows before editing, to find the right person to point at, or to judge a result. Example: `look()`, `look(picture="{{hat}}")`, `look(picture="latest")`

## Tool: add_reference
Adds a named reference. `name` is one word (letters, digits, - and _, up to 32) that instructions write as {{name}}; `note` says what it is in a few words. Give one source: `version` (a version of this session, for example "latest"); `source` and `ref` for any attached picture whose text names them (an imported picture, a film picture: the copy keeps its metadata); or the ids an attached picture's text names: `board`, `stack` and `board_version` for a Bulk picture, `scratch_session` and `scratch_image` for a Scratchpad picture. Use it when the user drops or attaches a picture to use in an edit. Example: `add_reference(name="hat", note="red wool hat", source="import", ref="<id>")`, `add_reference(name="front", version="original")`

## Tool: rename_reference
Renames a reference (it must stay unique and word-safe). Later instructions use the new name. Example: `rename_reference(reference="hat", name="redhat")`

## Tool: note_reference
Sets the note of a reference: what it is, in a few words. Use it so the State keeps what each reference is for. Example: `note_reference(reference="car", note="blue 1960s convertible, side view")`

## Tool: remove_reference
Removes a reference from the session. Versions that already used it keep working. Use it only when the user asked or the reference was a mistake. Example: `remove_reference(reference="hat")`

## Tool: edit
Queues an instruction edit of the main picture with Qwen-Image 2.1. `instruction` is one change, written as one plain English sentence that says what goes where, with {{name}} tags for the references it uses and a short "Keep …" clause for what stays; one change per edit. `count` makes that many seed variations (up to {{batch_max}}). `keep_identity` holds the faces and identity of the people (use it for outfit, background, light or expression changes). `size` gives a new size or shape, `seed` a fixed seed (with count 1), `from` a version to start from. The result says which reference is image 2, 3… Example: `edit(instruction="Put the hat from {{hat}} on the man on the left's head, matching the lighting and perspective. Keep his face, the background and the photo style unchanged.", keep_identity=true)`

## Tool: turn_camera
Turns the camera around the subject (the Multiple-Angles model). `view` is one of the twelve trained views ("front view", "front-right quarter view", "right side view", "back view", "back-left view", "left side view"…) or an azimuth in degrees (0 front, 90 right side, 180 back); `elevation` is "eye-level", "elevated", "high-angle" or "top-down"; `close_up` frames closer; `strength` 0 to 1.5 (default 0.8; at 1.0 some seeds copy the old view, so lower it when the view does not change). Use it to see the same subject from another side. Example: `turn_camera(view="back-left view", elevation="high-angle")`

## Tool: pose
The person takes the pose of a reference (a pose edit), keeping face, clothes, framing and background. `reference` is a reference showing the pose; `strength` 0 to 2. Use it for "make her stand like in {{pose}}". Example: `pose(reference="pose")`

## Tool: restage
Draws a new picture laid out like a reference: its `guide` is "depth", "canny", "lineart", "scribble" or "pose", and `prompt` says what the new picture shows. The reference gives the layout only. Use it to rebuild a scene on another picture's structure. Example: `restage(reference="sketch", guide="scribble", prompt="A night market street, warm lanterns, photo")`

## Tool: dress
Dresses the person in the outfit shown in a reference (the outfit-swap model). `what` names the garment in words ("the red coat"). The face, hair, hands, pose and background stay. Use it for outfit changes that come from a picture; a plain colour change is an edit. Example: `dress(reference="outfit", what="the red coat")`

## Tool: relight
Gives the same scene other light, everything else unchanged. `light` says how in words. Example: `relight(light="low golden sunset light from the right")`

## Tool: extend
Gives the picture a new shape or size; the model fills the new space. `aspect` ("16:9", "21:9", "9:16") or `size` ("2048x1152"); `fill` says what fills the new space (default: the same place, light and style). Example: `extend(aspect="21:9", fill="more of the quay and the sea")`

## Tool: next_scene
Makes the next moment or camera of the scene (the Next-Scene model). `words` lead with the camera ("The camera pulls back to show the whole street, then …"). Example: `next_scene(words="The camera moves closer to her face as she looks up")`

## Tool: enhance
Queues an enhancement of the main picture: a model upscale to the size, then a light redraw of fine detail (strength 0 to 0.6, default {{strength}}; 0 is the upscale alone). `prompt` says what to bring out; `upscaler` is "photo" (default) for photographs, "art" for illustrations, anime and renders. Use it last, when the picture is right and the user wants more resolution. Example: `enhance(size="4096x4096", upscaler="art")`

## Tool: resize
Queues a plain resize or crop to a size, no model. `fit` is "contain" (default, keeps the shape), "crop" (fills the box, centre crop) or "stretch". Example: `resize(size="1024x1024", fit="crop")`

## Tool: make_main
Makes a finished version the main picture; later edits start from it. Use it when the user prefers another version or after picking a good variation. Example: `make_main(version="<id>")`

## Tool: undo
Moves the main picture back to its parent; the undone version stays in the history. Use it when the user wants the last change gone. Example: `undo()`

## Tool: discard
Throws versions out (queued and running ones are stopped first). The original cannot be discarded. Use it only for versions the user asked to remove. Example: `discard(versions=["<id>"])`

## Tool: queue
Shows the work queue (waiting, running, failed) at once; with stop it stops all queued and running work of the session. It never waits: the work keeps running after your turn. Example: `queue()`, `queue(stop=true)`

## Tool: models
Lists the installed Qwen-Image 2.1 models and the LoRAs that fit it, and the session's setup. Use it before setup. Example: `models()`

## Tool: setup
Sets the session's model and LoRAs for edits (names from models; model "default" clears it; loras replaces the whole list, an empty list clears it). Enhancing never uses the LoRAs. Example: `setup(loras=[{"name":"qwen/Detail.safetensors","strength":0.8}])`

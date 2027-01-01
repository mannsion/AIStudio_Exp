/**
 * The vision service's HTTP contract (infrastructure/vision): where things are in a picture. Dependency-free: the Python
 * service implements it, the app (apps/desktop/src/server/vision/) and its tests import these types. Every coordinate is in
 * pixels of the picture as it was sent (x right, y down, origin at the top-left corner), every score 0–1.
 *
 * Endpoints (behind the gateway at <gateway>/vision; the prefix is stripped):
 * - `GET /health` liveness: 200 `{ ok: true }` while the server runs (the setup gate's health check).
 * - `GET /status` `VisionStatus`: the device, the pipeline and whether it is ready.
 * - `PUT /pipeline` a `VisionPipeline` (JSON): prepares it (converts `.pt` weights to ONNX once, loads, warms up) and makes
 *   it the one `/analyze` runs; answers 202 with the `VisionStatus`. The same pipeline again changes nothing.
 * - `POST /analyze` the picture's bytes as the body (`Content-Type: image/png | image/jpeg | image/webp`), or a multipart
 *   form with a `file` field; answers 200 with a `VisionResult`. 503 (with `Retry-After`) while not ready or the queue is
 *   full, 413 over `VISION_MAX_BYTES`, 415 for anything that is not a picture, 422 for a picture that cannot be decoded.
 *   Query: `analyzers` (comma-separated ids, default all but the `explicit` ones), `polygons` (`false` leaves outlines out),
 *   `box` (`x,y,width,height` in pixels): for the pose readers (`rtmw`, `dwpose`) the box stands in for the person
 *   detector: the yolo-pose analyzers do not run and each pose reader reads the one subject inside it (a person with its
 *   `analyzer`); `superanimal` reads it instead of the animals its detector finds and `dino` describes it instead of the
 *   whole picture. A box that is not four numbers with a positive size, lies outside the picture or has no analyzer to
 *   read it is refused with 400 `bad_box`. `tta` (comma-separated `VisionAugmentationId`s; the identity reading always runs):
 *   each pose reader (and `superanimal`) reads its subjects again under every augmentation, one batch each, and every
 *   person or animal it read gains its `augmentations`; an unknown id is refused with 400 `bad_tta`.
 */

export const VISION_API_VERSION = 1

/** A model file under the service's `/models` mount (Weightroom's ComfyUI view): `vision/yolo26x-seg.pt`. */
export type VisionWeights = string

/**
 * One analyzer of a pipeline. `.pt` weights are converted to ONNX once (cached by file hash, input size and converter
 * version); `.onnx` weights run as they are.
 * - `yolo-seg`: objects (80 COCO classes) with boxes and outlines.
 * - `yolo-detect`: objects with boxes only.
 * - `yolo-pose`: people with their 17 COCO body points.
 * - `dwpose`: 133 whole-body points (body, feet, 68 face points, both hands) for each person analyzer `on` found.
 * - `rtmw`: RTMW-x 384x288 (rtmlib's `rtmw-x` checkpoint, ONNX), the same 133 points, each with its `spread`: for each person
 *   analyzer `on` found, or without `on` the whole picture as one subject. `explicit`: it runs only when `analyzers` names it.
 * - `face-id`: faces found by SCRFD (`detector`, InsightFace antelopev2 `scrfd_10g_bnkps.onnx`) with their five landmarks,
 *   each aligned to 112x112 and embedded by ArcFace (`recognizer`, `glintr100.onnx`): a unit 512-vector per face.
 * - `dino`: DINOv3 ViT-S/16 features (onnx-community's `model.onnx` with its `model.onnx_data` beside it) of the `box` (or the
 *   whole picture) resized to 224x224: `VisionResult.features`. At most one per pipeline; no `conf`.
 * - `superanimal`: SuperAnimal-Quadruped (DeepLabCut, RTMPose-s 256x256, `.pt` converted to ONNX once): 39 points on each
 *   four-legged animal, each with its `spread`. The `box` is the one animal; without one the SSDLite `detector` finds the
 *   animals, and without a detector the whole picture is the one animal. `VisionResult.animals`.
 * - `parts`: NudeNet v3's body-part detector (`640m.onnx`, a raw YOLOv8 head; the picture padded black at its bottom and right
 *   to a square): exposed and covered breasts, genitals, buttocks, belly, armpits, feet and faces with their boxes,
 *   `VisionResult.parts`. `explicit`: it runs only when `analyzers` names it.
 * - `hands`: WiLoR's hand detector (an Ultralytics YOLOv8 `.pt`, converted once): every hand with the side it is (left or
 *   right, told from how the hand looks, palm or back), `VisionResult.handSides`. `explicit` as `parts`.
 */
export type VisionAnalyzer =
  | { id: string; kind: 'yolo-seg' | 'yolo-detect'; weights: VisionWeights; imgsz: number; conf: number }
  | { id: string; kind: 'yolo-pose'; weights: VisionWeights; imgsz: number; conf: number }
  | { id: string; kind: 'dwpose'; weights: VisionWeights; on: string; conf: number }
  | { id: string; kind: 'rtmw'; weights: VisionWeights; on?: string; conf: number; explicit?: boolean }
  | { id: string; kind: 'face-id'; detector: VisionWeights; recognizer: VisionWeights; conf: number }
  | { id: string; kind: 'dino'; weights: VisionWeights; explicit?: boolean }
  | { id: string; kind: 'superanimal'; weights: VisionWeights; detector?: VisionWeights; conf: number; explicit?: boolean }
  | { id: string; kind: 'parts' | 'hands'; weights: VisionWeights; imgsz: number; conf: number; explicit?: boolean }

/** What the service runs on every picture, in order (an analyzer with `on` reads the people an earlier one found). */
export type VisionPipeline = { id: string; label: string; analyzers: VisionAnalyzer[] }

export type VisionPoint = [x: number, y: number]
export type VisionBox = { x: number; y: number; width: number; height: number }
/** `spread` (`rtmw`, `superanimal`): the SimCC peak's second moment, pixels; left out when the model gave that point no response. */
export type VisionKeypoint = { name: string; x: number; y: number; score: number; spread?: number }

/** One object: its COCO label, its box and (`yolo-seg`) its outline, the largest contour of its mask, simplified. */
export type VisionObject = {
  id: number
  label: string
  classId: number
  score: number
  box: VisionBox
  /** Mask pixels (`yolo-seg`), else null. */
  area: number | null
  polygon: VisionPoint[] | null
}

/** A face from the whole-body points: its 68 points (iBUG order), the eyes' centres and the mouth. */
export type VisionFace = {
  box: VisionBox
  score: number
  landmarks: VisionKeypoint[]
  eyes: { left: VisionPoint | null; right: VisionPoint | null }
  /** Corners and centre of the outer lip line; `open` is the inner lips' gap over the mouth's width (0 closed). */
  mouth: { center: VisionPoint; left: VisionPoint; right: VisionPoint; open: number } | null
}

/** A hand from the whole-body points: the wrist, then four points per finger (thumb to little finger). */
export type VisionHand = { side: 'left' | 'right'; box: VisionBox; score: number; points: VisionKeypoint[] }

/**
 * A test-time augmentation of the pose readers, about the picture's centre: a horizontal flip, a roll of +-10 degrees, a
 * scale of 0.8 or 1.25 (the subject box keeps its size, so the subject fills less or more of it).
 */
export type VisionAugmentationId = 'flip' | 'roll+10' | 'roll-10' | 'scale0.8' | 'scale1.25'

/**
 * One reading under an augmentation: all the reader's points (133; an animal's 39) in the original picture's pixels (a flip's left and right swapped
 * back), named as in the identity reading (body, feet, face landmarks; hand points as `left_hand_wrist`, `right_hand_thumb_1`…).
 */
export type VisionAugmentation = { id: VisionAugmentationId; keypoints: VisionKeypoint[] }

/**
 * One person: the pose analyzer's box and 17 body points (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles:
 * `left_eye`…), the matching object (its outline) when a segmenting analyzer found the same person, and with whole-body
 * points the face, the hands and the feet. Points below the analyzer's confidence keep their place with a low score.
 */
export type VisionPerson = {
  id: number
  score: number
  box: VisionBox
  /** The id of the `VisionObject` that is this person (its outline), or null. */
  object: number | null
  body: VisionKeypoint[]
  face: VisionFace | null
  hands: VisionHand[]
  feet: VisionKeypoint[]
  /** A subject read by one pose reader (a `box` read, or `rtmw` on the whole picture): that analyzer's id; its body is the reader's 17. */
  analyzer?: string
  /** With `tta`: the pose reader's reading under each augmentation (`tta` order), mapped back to this picture. */
  augmentations?: VisionAugmentation[]
}

/** A face the `face-id` analyzer found: its box, its five landmarks (eyes, nose, mouth corners) and its ArcFace embedding (512, unit length). */
export type VisionFaceId = { box: VisionBox; score: number; landmarks: VisionPoint[]; embedding: number[] }
/** A body part NudeNet found (its class name as NudeNet writes it, e.g. `FEMALE_BREAST_EXPOSED`), best first. */
export type VisionPart = { id: number; label: string; classId: number; score: number; box: VisionBox }
/** A hand WiLoR's detector found and the side it is, best first. */
export type VisionHandSide = { id: number; label: string; classId: number; side: 'left' | 'right'; score: number; box: VisionBox }

/**
 * DINOv3 features of the picture (or its `box`): the CLS token and the 196 patch tokens (the 4 registers left out), each 384
 * numbers rounded to 4 decimals; the patches row by row over the `grid` (rows, columns), top-left first.
 */
export type VisionFeatures = { cls: number[]; patches: number[][]; grid: [14, 14] }

/**
 * A four-legged animal read by `superanimal`: its box (the `box` asked for, the detector's, or the whole picture), the mean
 * of its points' scores and its 39 points in DeepLabCut's SuperAnimal-Quadruped order and names (`nose`, `upper_jaw`, …,
 * `front_left_paw`, …, `body_middle_left`), each with its `spread`. With `tta`, its reading under each augmentation.
 */
export type VisionAnimal = {
  id: number
  score: number
  box: VisionBox
  analyzer: string
  keypoints: VisionKeypoint[]
  augmentations?: VisionAugmentation[]
}

export type VisionResult = {
  version: typeof VISION_API_VERSION
  image: { width: number; height: number }
  /** The pipeline that made it (its id) and where it ran. */
  pipeline: string
  device: 'cpu' | 'cuda'
  timings: { totalMs: number; byAnalyzer: Record<string, number> }
  objects: VisionObject[]
  people: VisionPerson[]
  /** Faces from a `face-id` analyzer, largest first (empty without one). */
  faces: VisionFaceId[]
  /** Animals from a `superanimal` analyzer, in reading order; present only when one ran. */
  animals?: VisionAnimal[]
  /** The `dino` analyzer's features; present only when it ran. */
  features?: VisionFeatures
  /** Body parts from a `parts` analyzer; present only when one ran. */
  parts?: VisionPart[]
  /** Hands and their sides from a `hands` analyzer; present only when one ran. */
  handSides?: VisionHandSide[]
  /** Counts: people, and objects by label (people included under `person`). */
  summary: { people: number; objects: Record<string, number> }
}

/** The CPU as the service sees it: what a CPU run needs (AVX2) and what makes it fast (AVX-512, VNNI). */
export type VisionCpu = {
  model: string
  logical: number
  physical: number
  /** Threads ONNX Runtime uses: the physical cores the container may use (its affinity and CPU quota), or `VISION_THREADS`. */
  threads: number
  flags: { avx2: boolean; fma: boolean; avx512: boolean; vnni: boolean; bf16: boolean }
  capable: boolean
}

export type VisionStatus = {
  ok: boolean
  version: typeof VISION_API_VERSION
  /** idle: no pipeline yet · preparing: converting, loading or warming up · ready · failed: `error` says why. */
  state: 'idle' | 'preparing' | 'ready' | 'failed'
  pipeline: { id: string; label: string; hash: string } | null
  /** What preparing does now ("Converting yolo26x-seg.pt to ONNX (1024 px)"), and how far through the analyzers it is. */
  detail: string | null
  progress: { done: number; total: number } | null
  device: { kind: 'cpu' | 'cuda'; name: string; providers: string[] }
  cpu: VisionCpu
  models: { analyzer: string; weights: VisionWeights; onnx: string; bytes: number; loadMs: number }[]
  /** Pictures waiting behind the one being analyzed. */
  queue: number
  error: string | null
}

/** An error body: what went wrong in a sentence the app can show as it is. */
export type VisionError = { ok: false; error: { code: string; message: string } }

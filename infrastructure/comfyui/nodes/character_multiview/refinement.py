import logging
import math


LOGGER = logging.getLogger(__name__)
VIEWS = ("reference", "front", "left", "back", "right")
REGIONS = ("face", "hand")
MAX_SEED = 2**64 - 1
# Final images use a standing full-body A-pose. Hands stay above the lower
# leg/foot band; a hand detector can otherwise classify an exposed foot as a hand.
HAND_MAX_CENTER_Y = 0.78


class AIStudioDetailerHook:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED}),
            "view": (list(VIEWS),),
            "region": (list(REGIONS),),
        }}

    RETURN_TYPES = ("DETAILER_HOOK",)
    FUNCTION = "create"
    CATEGORY = "AIStudio/Character"

    def create(self, seed, view, region):
        if type(seed) is not int or not 0 <= seed <= MAX_SEED:
            raise ValueError("seed must be an unsigned 64-bit integer.")
        if view not in VIEWS or region not in REGIONS:
            raise ValueError("The detailer requires a known character view and face or hand region.")
        # Impact supplies the crop, mask, sampler and paste implementation. Import
        # its public hook only at execution, after custom-node registration.
        from impact.hooks import DetailerHook

        class SharedSeedHook(DetailerHook):
            def post_detection(self, segs):
                if region == "hand":
                    height = segs[0][0]
                    accepted = [seg for seg in segs[1]
                                if (seg.bbox[1] + seg.bbox[3]) / 2 < height * HAND_MAX_CENTER_Y]
                    rejected = len(segs[1]) - len(accepted)
                    if rejected:
                        LOGGER.warning("Regional refinement %s/hand: rejected %d detection(s) "
                                       "in the lower leg/foot band", view, rejected)
                        segs = segs[0], accepted
                count = len(segs[1])
                if count:
                    LOGGER.info("Regional refinement %s/%s: detected %d region(s)", view, region, count)
                else:
                    LOGGER.warning("Regional refinement %s/%s: no regions detected; "
                                   "this regional pass preserves the image", view, region)
                return segs

            def pre_ksample(self, model, offset_seed, steps, cfg, sampler_name, scheduler,
                            positive, negative, latent, denoise):
                # Impact increments the seed per region and cycle. Restore the
                # run's exact seed before sampling, including UInt64 maximum.
                return model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise

        return (SharedSeedHook(),)


class AIStudioFaceIdentity:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "ipadapter": ("IPADAPTER",),
            "clip_vision": ("CLIP_VISION",),
            "image": ("IMAGE",),
            "segs": ("SEGS",),
            "strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "AIStudio/Character"

    def apply(self, model, ipadapter, clip_vision, image, segs, strength):
        if type(strength) not in (int, float) or not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Face identity strength must be a finite number from 0 to 1.")
        if strength == 0:
            return (model,)
        if len(image.shape) != 4 or image.shape[0] != 1 or image.shape[-1] not in (3, 4):
            raise ValueError("Face identity requires one RGB or RGBA reference image.")
        from impact import core
        import nodes

        segs = core.segs_scale_match(segs, image.shape)
        if not segs[1]:
            LOGGER.warning("Face identity: no reference face detected; "
                           "regional refinement uses the unpatched model")
            return (model,)
        largest = max(segs[1], key=lambda seg: max(0, seg.bbox[2] - seg.bbox[0])
                      * max(0, seg.bbox[3] - seg.bbox[1]))
        height, width = image.shape[1:3]
        x1, y1, x2, y2 = largest.crop_region
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(width, int(x2)), min(height, int(y2))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Detected reference face has an empty crop region.")
        crop = image[:, y1:y2, x1:x2, :3]
        try:
            prepare = nodes.NODE_CLASS_MAPPINGS["PrepImageForClipVision"]()
            adapter = nodes.NODE_CLASS_MAPPINGS["IPAdapterAdvanced"]()
        except KeyError as error:
            raise RuntimeError("Face identity requires the installed IPAdapter Plus nodes.") from error
        prepared = prepare.prep_image(crop, interpolation="LANCZOS", crop_position="pad", sharpening=0)[0]
        LOGGER.info("Face identity: conditioning regional refinement on detected reference crop %dx%d",
                    x2 - x1, y2 - y1)
        result = adapter.apply_ipadapter(
            model=model, ipadapter=ipadapter, clip_vision=clip_vision, image=prepared,
            weight=strength, weight_type="linear", combine_embeds="concat",
            start_at=0.0, end_at=1.0, embeds_scaling="V only",
        )
        return (result[0],)

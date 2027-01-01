"""ComfyUI objects from merged state dicts: the diffusion model, the text encoder, the VAE or a whole checkpoint, plus the
INT8 ConvRot preview quantization of the in-RAM copy."""

import json
import logging
import re

import torch


def state_bytes(sd):
    return sum(tensor.numel() * tensor.element_size() for tensor in sd.values())


def embedding_directory():
    import folder_paths

    return folder_paths.get_folder_paths("embeddings")


def quantize_preview(sd, preview, *, device, key_prefix="", stats=None):
    """Replaces the listed 2-D weights of `sd` with ComfyUI's on-disk INT8 tensorwise format (int8 data, `weight_scale`,
    `comfy_quant`; ConvRot when `preview.convrot`) so the loader builds quantized layers. All or nothing: on any failure `sd`
    is left untouched. Returns the number of layers quantized (0 = full precision kept)."""
    import comfy.quant_ops as quant_ops

    patterns = [re.compile(pattern) for pattern in preview["layers"]]
    convrot = preview.get("convrot", True)
    pending = {}
    skipped = 0
    try:
        for key, weight in sd.items():
            if not key.startswith(key_prefix) or not key.endswith(".weight"):
                continue
            layer = key[len(key_prefix):-len(".weight")]
            if not any(pattern.match(layer) for pattern in patterns) or weight.dim() != 2 or not weight.is_floating_point():
                continue
            group = int(preview.get("groupsize", 256))
            # the rotation needs a power-of-4 group that divides the input width (as ComfyUI's own packers do)
            while group > 4 and weight.shape[-1] % group:
                group //= 4
            if convrot and weight.shape[-1] % group:
                skipped += 1
                continue
            qdata, params = quant_ops.TensorWiseINT8Layout.quantize(
                weight.to(device), is_weight=True, per_channel=True, convrot=convrot, convrot_groupsize=group,
            )
            conf = {"format": "int8_tensorwise"}
            if convrot:
                conf.update({"convrot": True, "convrot_groupsize": group})
            base = key_prefix + layer
            pending[key] = qdata.to("cpu")
            pending[base + ".weight_scale"] = params.scale.to("cpu")
            pending[base + ".comfy_quant"] = torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)
    except Exception as error:
        logging.warning("aistudio-merge: INT8 preview failed, keeping full precision: %s", error)
        if stats is not None:
            stats.warn(f"INT8 preview failed ({error}); the candidate stays in full precision.")
        return 0
    if skipped and stats is not None:
        stats.warn(f"{skipped} preview layers have a width the ConvRot group does not divide; they stay in full precision.")
    sd.update(pending)
    return sum(1 for key in pending if key.endswith(".comfy_quant"))


def build_model(sd):
    import comfy.sd

    model = comfy.sd.load_diffusion_model_state_dict(sd, model_options={})
    if model is None:
        raise ValueError("ComfyUI did not recognise the merged weights as a diffusion model.")
    return model


def clip_type_of(name):
    import comfy.sd

    try:
        return comfy.sd.CLIPType[name.upper()]
    except KeyError:
        raise ValueError(f"Unknown ComfyUI CLIP type '{name}'.") from None


def build_text_encoder(sd, clip_type):
    import comfy.sd

    return comfy.sd.load_text_encoder_state_dicts([sd], embedding_directory=embedding_directory(), clip_type=clip_type_of(clip_type))


def build_vae(sd):
    import comfy.sd

    return comfy.sd.VAE(sd=sd)


def build_checkpoint(sd):
    """(model, clip, vae) of one checkpoint-layout state dict (all prefixes in place)."""
    import comfy.sd

    found = comfy.sd.load_state_dict_guess_config(sd, output_vae=True, output_clip=True, embedding_directory=embedding_directory())
    if found is None or found[0] is None:
        raise ValueError("ComfyUI did not recognise the merged weights as a checkpoint.")
    model, clip, vae, _ = found
    return model, clip, vae

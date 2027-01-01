import torch
import torch.nn.functional as functional


def validate_view(image, name):
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] != 1:
        raise ValueError(f"{name} must contain exactly one IMAGE with shape [1, H, W, C].")
    if image.shape[-1] not in (3, 4) or min(image.shape[1:3]) < 1:
        raise ValueError(f"{name} must be a nonempty RGB or RGBA image.")
    if not image.is_floating_point() or not torch.isfinite(image).all():
        raise ValueError(f"{name} pixels must be finite floating-point values.")


def recenter_view(image, mask, size, border_ratio, background):
    """Crop to the foreground, scale its longer side to size * (1 - 2 * border)
    and center it on a square canvas, like Hunyuan3D's own ImageProcessorV2.

    The 2mv pipeline skips that preprocessing, so every view is normalized
    here. A standing figure's height dominates every view, so independent
    normalization keeps one body scale across front, back and side views.
    Returns RGBA when background is negative, else RGB over that gray level,
    plus the matching foreground mask.
    """
    validate_view(image, "image")
    if not isinstance(mask, torch.Tensor) or mask.ndim != 3 or mask.shape[0] != 1 or mask.shape[1:] != image.shape[1:3]:
        raise ValueError("Foreground mask must match the single image's dimensions.")
    alpha = mask.to(image).clamp(0, 1)[0]
    if image.shape[-1] == 4:
        alpha = alpha * image[0, ..., 3]
    rows = torch.nonzero(alpha.amax(dim=1) > 0.5).flatten()
    columns = torch.nonzero(alpha.amax(dim=0) > 0.5).flatten()
    if len(rows) == 0 or len(columns) == 0:
        raise ValueError("Foreground mask contains no object.")
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(columns[0]), int(columns[-1]) + 1
    rgba = torch.cat((image[0, top:bottom, left:right, :3], alpha[top:bottom, left:right, None]), dim=-1)
    height, width = bottom - top, right - left
    scale = size * (1 - 2 * border_ratio) / max(height, width)
    target = (max(1, round(height * scale)), max(1, round(width * scale)))
    resized = functional.interpolate(rgba.movedim(-1, 0)[None], size=target, mode="bicubic", align_corners=False, antialias=True)[0].clamp(0, 1)
    canvas = torch.zeros((4, size, size), dtype=resized.dtype, device=resized.device)
    y, x = (size - target[0]) // 2, (size - target[1]) // 2
    canvas[:, y:y + target[0], x:x + target[1]] = resized
    color, coverage = canvas[:3], canvas[3:4]
    if background < 0:
        result = torch.cat((color * (coverage > 0), coverage), dim=0)
    else:
        result = color * coverage + background * (1 - coverage)
    return result.movedim(0, -1)[None], coverage

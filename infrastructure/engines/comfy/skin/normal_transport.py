"""Rebase a composed tangent normal without discarding its detail component."""
import numpy as np


def transport(old_base, new_base, composed):
    """Invert and reapply the exact RNM matrix used by _blend_normals.

    Inputs are RGB floats in [0, 1]. Invalid or nearly singular pixels retain
    their original value and are counted for review.
    """
    old = np.asarray(old_base, dtype=np.float32)
    new = np.asarray(new_base, dtype=np.float32)
    source = np.asarray(composed, dtype=np.float32)
    if old.shape != new.shape or old.shape != source.shape or old.shape[-1] != 3:
        raise ValueError('Normal maps must have the same RGB dimensions.')
    t = old * np.array([2., 2., 2.], dtype=np.float32) + np.array([-1., -1., 0.], dtype=np.float32)
    nt = new * np.array([2., 2., 2.], dtype=np.float32) + np.array([-1., -1., 0.], dtype=np.float32)
    vector = source * 2 - 1
    denominator = (t * t).sum(axis=-1, keepdims=True) - t[..., 2:]
    valid = np.isfinite(t).all(axis=-1) & np.isfinite(nt).all(axis=-1) & np.isfinite(vector).all(axis=-1)
    valid &= (np.abs(denominator[..., 0]) > 1e-5) & (nt[..., 2] > 1e-4)
    safe = np.where(np.abs(denominator) > 1e-5, denominator, 1.)
    detail = -vector + t * ((t * vector).sum(axis=-1, keepdims=True) / safe)
    rebased = nt * ((nt * detail).sum(axis=-1, keepdims=True) / np.maximum(nt[..., 2:], 1e-4)) - detail
    lengths = np.linalg.norm(rebased, axis=-1, keepdims=True)
    valid &= np.isfinite(lengths[..., 0]) & (lengths[..., 0] > 1e-6)
    corrected = rebased / np.maximum(lengths, 1e-6) * .5 + .5
    return np.where(valid[..., None], np.clip(corrected, 0, 1), source), int(np.count_nonzero(~valid))

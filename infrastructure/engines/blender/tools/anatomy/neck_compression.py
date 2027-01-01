"""Bounded parent-chain compression of cervical skin influences."""
import math
import numpy as np


def compress(weights, point, neck, head, up, height, head_name, neck_name, shoulder_names):
    """Merge Head into Neck when its worst-case 30-degree error is bounded.

    Only five-influence cervical vertices sharing shoulder or arm support are
    considered. A single merge choice prevents per-vertex cost ranking from
    introducing new support flips. Positions share one coordinate frame.
    """
    values = {name: float(weight) for name, weight in weights if weight > 0}
    if len(values) != 5 or height <= 0 or head_name not in values or neck_name not in values or not any(name in values for name in shoulder_names):
        return None
    point, neck, head, up = (np.asarray(value, dtype=np.float64) for value in (point, neck, head, up))
    if np.linalg.norm(point - neck) >= .13 * height or np.dot(point - head, up) > .01 * height:
        return None
    total = sum(values.values())
    bound = values[head_name] / total * np.linalg.norm(point - head) * (2 * math.sin(math.radians(15)))
    if bound > .0025 * height:
        return None
    values[neck_name] += values.pop(head_name)
    return tuple(sorted((name, weight / total) for name, weight in values.items())), head_name, float(bound)

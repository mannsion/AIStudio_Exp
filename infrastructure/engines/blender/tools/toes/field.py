"""Shared toe-web retraction field and analytic Jacobian."""
import numpy as np


def deform(query, plans, height, floor, strength=1.0):
    result = query.copy()
    a = np.zeros(len(query), dtype=np.float64)
    b = np.ones(len(query), dtype=np.float64)
    c = np.zeros(len(query), dtype=np.float64)
    for plan in plans:
        for cut in plan['cuts']:
            if cut['alreadyOpen']:
                continue
            half_width = height * .0025
            delta_x = query[:, 0].astype(np.float64) - cut['x']
            transverse = np.abs(delta_x) / half_width
            lateral = np.where(transverse < 1, .5 + .5 * np.cos(np.pi * np.minimum(transverse, 1)), 0.)
            lateral_derivative = np.where(transverse < 1, -.5 * np.pi / half_width * np.sin(np.pi * np.minimum(transverse, 1)) * np.sign(delta_x), 0.)
            relative_z = (query[:, 2].astype(np.float64) - floor) / height
            taper = np.clip((.055 - relative_z) / .01, 0, 1)
            vertical = taper * taper * (3 - 2 * taper)
            vertical_derivative = np.where((relative_z > .045) & (relative_z < .055), -6 * taper * (1 - taper) / (.01 * height), 0.)
            weight = lateral * vertical
            distance = np.maximum(-query[:, 1].astype(np.float64) - cut['frontStart'], 0.)
            scale = max((cut['frontEnd'] - cut['frontStart']) * .06, height * 1e-6)
            exponential = np.exp(-distance / scale)
            displacement = .90 * strength * (distance - scale * (1 - exponential))
            result[:, 1] += (weight * displacement).astype(result.dtype)
            a += lateral_derivative * vertical * displacement
            b -= .90 * strength * weight * (1 - exponential)
            c += lateral * vertical_derivative * displacement
    return result, a, b, c


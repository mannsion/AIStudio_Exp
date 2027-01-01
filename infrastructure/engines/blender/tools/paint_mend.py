"""Inside Blender: the paint of a quick 3D guess of a person, mended where the guess itself was unsure of it. A person stands head up (+Z in Blender), as body.py measures them."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def mend(obj, sure=0.98, chin=None):
    """What the guess could not paint it leaves grey or rust and marks see-through: on one person a few shards at the fingertips, on another both shins, the feet and
    a band round each wrist, and the view drawn over that band gets a bracelet. Those places take their colour from the sure paint around them, over the surface;
    every texel the guess is sure of stays as it is, and so does the whole head: its eyes are see-through for a reason, and a head with no eyes says nothing of where
    it looks. Returns the share of the surface that was mended."""
    mesh = obj.data
    slot = next((s for s in obj.material_slots if s.material is not None and s.material.use_nodes), None)
    if slot is None or mesh.uv_layers.active is None or not len(mesh.vertices):
        return 0.0
    tree = slot.material.node_tree
    principled = next((n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    base = principled.inputs['Base Color'] if principled is not None else None
    picture = base.links[0].from_node if base is not None and base.links else None
    if picture is None or picture.type != 'TEX_IMAGE' or picture.image is None:
        return 0.0
    width, height = picture.image.size
    if not width or not height:
        return 0.0
    pixels = np.empty(width * height * 4, dtype=np.float32)
    picture.image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(height, width, 4)
    corners = len(mesh.loops)
    uv = np.empty(corners * 2, dtype=np.float32)
    mesh.uv_layers.active.data.foreach_get('uv', uv)
    uv = np.clip(uv.reshape(-1, 2), 0.0, 1.0 - 1e-6)
    of = np.empty(corners, dtype=np.int32)
    mesh.loops.foreach_get('vertex_index', of)
    seen = pixels[(uv[:, 1] * height).astype(np.int64), (uv[:, 0] * width).astype(np.int64)]
    if float(seen[:, 3].min()) >= sure:
        return 0.0
    # the paint is cut into thousands of patches, each with its own copy of the vertices along its edge: the surface is whole again once what stands in one place is one point
    count = len(mesh.vertices)
    where = np.empty(count * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', where)
    where = where.reshape(-1, 3)
    grain = float(np.ptp(where, axis=0).max()) * 1e-5 or 1e-9
    _, place = np.unique(np.round(where / grain).astype(np.int64), axis=0, return_inverse=True)
    place = place.reshape(-1)
    places = int(place.max()) + 1
    at = place[of]
    # the head, from the chin up, keeps the paint it has
    if chin is None:
        try:
            import body
            chin = float(body.measure(where.astype(np.float64))['chin'])
        except Exception:
            chin = float(where[:, 2].max() - 0.16 * np.ptp(where[:, 2]))
    head = np.zeros(places, dtype=bool)
    head[place[where[:, 2] > chin]] = True
    good = (seen[:, 3] >= sure) | head[at]
    if good.all():
        return 0.0
    known = (np.bincount(at[good], minlength=places) > 0) & (np.bincount(at[~good], minlength=places) == 0)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get('vertices', edges)
    a, b = place[edges.reshape(-1, 2)].T
    # the ring round an unsure place has its grey bled into it
    beside = np.zeros(places, dtype=bool)
    beside[a[~known[b]]] = True
    beside[b[~known[a]]] = True
    known &= ~beside | head
    if not known.any():
        return 0.0
    sums = np.stack([np.bincount(at[good], weights=seen[good, k], minlength=places) for k in range(3)], axis=1)
    colour = np.zeros((places, 3))
    colour[known] = sums[known] / np.bincount(at[good], minlength=places)[known, None]
    filled = known.copy()
    for _ in range(4096):
        into_a, into_b = filled[b] & ~filled[a], filled[a] & ~filled[b]
        if not into_a.any() and not into_b.any():
            break
        to = np.concatenate([a[into_a], b[into_b]])
        source = np.concatenate([b[into_a], a[into_b]])
        reached = np.bincount(to, minlength=places)
        new = reached > 0
        for k in range(3):
            colour[new, k] = np.bincount(to, weights=colour[source, k], minlength=places)[new] / reached[new]
        filled |= new
    free = filled & ~known
    ties = np.bincount(a, minlength=places) + np.bincount(b, minlength=places)
    for _ in range(24):
        around = np.stack([np.bincount(a, weights=colour[b, k], minlength=places) + np.bincount(b, weights=colour[a, k], minlength=places) for k in range(3)], axis=1)
        colour[free] = around[free] / np.maximum(ties[free, None], 1)
    # a picture of bytes is read as it is stored; a colour on the mesh is linear
    if not picture.image.is_float:
        colour = np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)
    mended = mesh.color_attributes.new('mended', 'FLOAT_COLOR', 'POINT')
    values = np.ones((count, 4), dtype=np.float32)
    values[:, :3] = colour[place]
    values[:, 3] = ~head[place]
    mended.data.foreach_set('color', values.ravel())
    carried = tree.nodes.new('ShaderNodeAttribute')
    carried.attribute_name = 'mended'
    certain = tree.nodes.new('ShaderNodeMath')
    certain.operation = 'GREATER_THAN'
    certain.inputs[1].default_value = sure - 0.005
    tree.links.new(picture.outputs['Alpha'], certain.inputs[0])
    # the picture where it is sure, and everywhere on the head
    kept = tree.nodes.new('ShaderNodeMath')
    kept.operation = 'SUBTRACT'
    kept.inputs[0].default_value = 1.0
    tree.links.new(carried.outputs['Alpha'], kept.inputs[1])
    own = tree.nodes.new('ShaderNodeMath')
    own.operation = 'MAXIMUM'
    tree.links.new(certain.outputs[0], own.inputs[0])
    tree.links.new(kept.outputs[0], own.inputs[1])
    mix = tree.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    tree.links.new(own.outputs[0], mix.inputs[0])
    tree.links.new(carried.outputs['Color'], mix.inputs[6])
    tree.links.new(picture.outputs['Color'], mix.inputs[7])
    tree.links.new(mix.outputs[2], base)
    return float((~good).mean())

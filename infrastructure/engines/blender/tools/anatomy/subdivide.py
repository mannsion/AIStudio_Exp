"""Prepare a template's authored quads for the hero export."""


def prepare_hero_mesh(human, rig):
    """Subdivide once after the visibility mask and before the armature."""
    arms = [i for i, modifier in enumerate(human.modifiers) if modifier.type == 'ARMATURE' and modifier.object == rig]
    if len(arms) != 1:
        raise RuntimeError('Template must have exactly one authored armature modifier')
    if any(modifier.type == 'SUBSURF' for modifier in human.modifiers):
        raise RuntimeError('Template already has a subdivision modifier')
    if any(modifier.type not in ('ARMATURE', 'MASK') and modifier.show_viewport for modifier in human.modifiers):
        raise RuntimeError('Template has an unsupported active modifier')
    # MPFB can create its helper mask after the armature. Remove helpers first
    # so their hidden geometry cannot influence the subdivision boundary.
    for mask in [modifier for modifier in human.modifiers if modifier.type == 'MASK']:
        mask_index = list(human.modifiers).index(mask)
        arm_index = list(human.modifiers).index(human.modifiers[arms[0]])
        if mask_index > arm_index:
            human.modifiers.move(mask_index, arm_index)
            arms[0] += 1
    modifier = human.modifiers.new('Hero subdivision', 'SUBSURF')
    modifier.subdivision_type = 'CATMULL_CLARK'
    modifier.levels = 1
    modifier.render_levels = 1
    human.modifiers.move(len(human.modifiers) - 1, arms[0])

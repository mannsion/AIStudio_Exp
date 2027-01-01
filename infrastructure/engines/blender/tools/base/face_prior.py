"""Style priors for the base head: a beautiful face from the base's own face targets with no portrait at all.
A key is 'category/name'; '{s}' stands for the paired targets l- and r-. Weights may pass 1 where the head stays clean (see SAFE)."""

PRIORS = {
    'neutral': {'targets': {}},
    # the mean of the fits to the concept portraits of anime characters (they share one set of proportions), refined by eye: soft heart-shaped face, large eyes set low,
    # a small neat nose and mouth, a delicate chin, a rounded skull that carries hair
    'anime': {
        'targets': {
            'face_eyeline': 0.07, 'face_chin_up': 0.54, 'face_jaw_taper': 1.0,
            'head/head-oval': 0.68, 'head/head-fat-decr': 0.14, 'head/head-scale-vert-decr': 0.07, 'forehead/forehead-temple-incr': 0.16, 'head/head-scale-horiz-incr': 0.05, 'head/head-scale-depth-incr': 0.15, 'forehead/forehead-trans-forward': 0.5, 'forehead/forehead-nubian-incr': 0.35, 'face_dome': 0.35,
            'eyes/{s}-eye-scale-incr': 1.0, 'eyes/{s}-eye-height2-incr': 0.4, 'eyes/{s}-eye-height3-incr': 0.33, 'eyes/{s}-eye-height1-decr': 0.12,
            'eyes/{s}-eye-corner1-up': 0.19, 'eyes/{s}-eye-corner2-down': 0.39, 'eyes/{s}-eye-trans-out': 0.55, 'eyes/{s}-eye-trans-up': 0.09,
            'nose/nose-scale-horiz-decr': 0.3, 'nose/nose-scale-vert-decr': 0.3, 'nose/nose-scale-depth-decr': 0.55, 'nose/nose-point-up': 0.15, 'nose/nose-flaring-decr': 0.5, 'nose/nose-nostrils-width-decr': 0.3,
            'mouth/mouth-upperlip-volume-incr': 0.45, 'mouth/mouth-lowerlip-volume-incr': 0.55, 'mouth/mouth-cupidsbow-incr': 0.4, 'mouth/mouth-angles-up': 0.25,
            'mouth/mouth-upperlip-height-decr': 0.22, 'mouth/mouth-lowerlip-height-decr': 0.15, 'mouth/mouth-scale-vert-decr': 0.24, 'mouth/mouth-trans-down': 0.31,
            'chin/chin-width-decr': 0.72, 'chin/chin-height-decr': 0.16, 'chin/chin-jaw-drop-decr': 0.11,
            'cheek/{s}-cheek-bones-decr': 0.38, 'cheek/{s}-cheek-inner-incr': 0.19, 'cheek/{s}-cheek-volume-incr': 0.25,
        },
    },
}


def expand(targets):
    out = {}
    for key, w in targets.items():
        if '{s}' in key:
            out[key.replace('{s}', 'l')] = w
            out[key.replace('{s}', 'r')] = w
        else:
            out[key] = w
    return out


# the largest weight of each target (and field) at which the anime-prior head stays clean, measured by tests/face_safe_range.py: no face folds over, no edge is crushed (below a quarter of its length)
# or stretched (past three times), the skin does not enter the eyeball. Weights are tested up to 3.
SAFE = {
    'cheek/{s}-cheek-bones-decr': 3.0,
    'cheek/{s}-cheek-bones-incr': 3.0,
    'cheek/{s}-cheek-inner-decr': 3.0,
    'cheek/{s}-cheek-inner-incr': 2.0,
    'cheek/{s}-cheek-trans-down': 2.5,
    'cheek/{s}-cheek-trans-up': 1.0,
    'cheek/{s}-cheek-volume-decr': 1.5,
    'cheek/{s}-cheek-volume-incr': 3.0,
    'chin/chin-bones-decr': 3.0,
    'chin/chin-bones-incr': 2.5,
    'chin/chin-height-decr': 1.5,
    'chin/chin-height-incr': 0.75,
    'chin/chin-jaw-drop-decr': 3.0,
    'chin/chin-jaw-drop-incr': 2.0,
    'chin/chin-prognathism-decr': 0.5,
    'chin/chin-prognathism-incr': 0.75,
    'chin/chin-prominent-decr': 2.5,
    'chin/chin-prominent-incr': 1.5,
    'chin/chin-triangle': 3.0,
    'chin/chin-width-decr': 2.0,
    'chin/chin-width-incr': 2.0,
    'eyes/{s}-eye-bag-decr': 3.0,
    'eyes/{s}-eye-bag-incr': 1.5,
    'eyes/{s}-eye-corner1-down': 2.0,
    'eyes/{s}-eye-corner1-up': 1.5,
    'eyes/{s}-eye-corner2-down': 2.0,
    'eyes/{s}-eye-corner2-up': 3.0,
    'eyes/{s}-eye-eyefold-down': 0.25,
    'eyes/{s}-eye-eyefold-up': 1.5,
    'eyes/{s}-eye-height1-decr': 1.5,
    'eyes/{s}-eye-height1-incr': 2.0,
    'eyes/{s}-eye-height2-decr': 1.5,
    'eyes/{s}-eye-height2-incr': 1.5,
    'eyes/{s}-eye-height3-decr': 1.5,
    'eyes/{s}-eye-height3-incr': 2.5,
    'eyes/{s}-eye-scale-decr': 3.0,
    'eyes/{s}-eye-scale-incr': 2.4,
    'eyes/{s}-eye-trans-down': 1.5,
    'eyes/{s}-eye-trans-in': 2.0,
    'eyes/{s}-eye-trans-out': 1.5,
    'eyes/{s}-eye-trans-up': 0.5,
    'face_chin_up': 2.0,
    'face_dome': 3.0,
    'face_eyeline': 1.25,
    'face_jaw_taper': 3.0,
    'face_skull_up': 3.0,
    'forehead/forehead-nubian-decr': 1.5,
    'forehead/forehead-nubian-incr': 3.0,
    'forehead/forehead-scale-vert-decr': 3.0,
    'forehead/forehead-scale-vert-incr': 3.0,
    'forehead/forehead-temple-decr': 3.0,
    'forehead/forehead-temple-incr': 3.0,
    'forehead/forehead-trans-forward': 3.0,
    'head/head-fat-decr': 3.0,
    'head/head-oval': 1.5,
    'head/head-round': 0.75,
    'head/head-scale-depth-decr': 1.5,
    'head/head-scale-depth-incr': 2.0,
    'head/head-scale-horiz-decr': 1.25,
    'head/head-scale-horiz-incr': 3.0,
    'head/head-scale-vert-decr': 1.5,
    'head/head-scale-vert-incr': 2.5,
    'mouth/mouth-angles-down': 2.5,
    'mouth/mouth-angles-up': 1.5,
    'mouth/mouth-cupidsbow-incr': 2.5,
    'mouth/mouth-lowerlip-height-decr': 2.5,
    'mouth/mouth-lowerlip-height-incr': 1.5,
    'mouth/mouth-lowerlip-volume-decr': 1.5,
    'mouth/mouth-lowerlip-volume-incr': 3.0,
    'mouth/mouth-scale-depth-decr': 1.5,
    'mouth/mouth-scale-depth-incr': 2.5,
    'mouth/mouth-scale-horiz-decr': 1.5,
    'mouth/mouth-scale-horiz-incr': 1.25,
    'mouth/mouth-scale-vert-decr': 1.5,
    'mouth/mouth-scale-vert-incr': 1.0,
    'mouth/mouth-trans-down': 1.0,
    'mouth/mouth-trans-up': 1.0,
    'mouth/mouth-upperlip-height-decr': 2.5,
    'mouth/mouth-upperlip-height-incr': 3.0,
    'mouth/mouth-upperlip-volume-decr': 2.5,
    'mouth/mouth-upperlip-volume-incr': 3.0,
    'nose/nose-base-down': 1.25,
    'nose/nose-base-up': 1.25,
    'nose/nose-flaring-decr': 0.75,
    'nose/nose-flaring-incr': 0.75,
    'nose/nose-hump-decr': 3.0,
    'nose/nose-nostrils-width-decr': 1.0,
    'nose/nose-nostrils-width-incr': 1.0,
    'nose/nose-point-down': 0.75,
    'nose/nose-point-up': 1.5,
    'nose/nose-scale-depth-decr': 1.0,
    'nose/nose-scale-depth-incr': 1.0,
    'nose/nose-scale-horiz-decr': 1.0,
    'nose/nose-scale-horiz-incr': 2.0,
    'nose/nose-scale-vert-decr': 2.0,
    'nose/nose-scale-vert-incr': 1.25,
    'nose/nose-trans-down': 1.5,
    'nose/nose-trans-up': 1.5,
    'nose/nose-volume-decr': 1.5,
    'nose/nose-volume-incr': 2.0,
    'nose/nose-width1-decr': 2.0,
    'nose/nose-width1-incr': 3.0,
    'nose/nose-width2-decr': 2.0,
    'nose/nose-width2-incr': 3.0,
    'nose/nose-width3-decr': 0.75,
    'nose/nose-width3-incr': 0.5,
}

# the natural proportions of the base, refined to attractive: a touch more open eyes, softer nose, fuller soft lips, cleaner jaw
REALISTIC = {
    'eyes/{s}-eye-scale-incr': 0.15, 'eyes/{s}-eye-height2-incr': 0.12, 'eyes/{s}-eye-bag-decr': 0.3, 'nose/nose-scale-horiz-decr': 0.12, 'nose/nose-scale-depth-decr': 0.1,
    'mouth/mouth-upperlip-volume-incr': 0.15, 'mouth/mouth-lowerlip-volume-incr': 0.2, 'mouth/mouth-cupidsbow-incr': 0.15, 'chin/chin-width-decr': 0.12,
    'cheek/{s}-cheek-bones-incr': 0.1, 'face_jaw_taper': 0.12, 'head/head-oval': 0.2,
}

# words of a design that move the face a little: (pattern, [(target stem, amount)]); a stem with incr / decr is one signed control, a name with up / down / a single key adds to it
WORDS = [
    (r'\b(large|big|huge|enormous|wide|round|expressive)[ ,a-z-]{0,20}eyes', [('eyes/{s}-eye-scale', 0.35)]),
    (r'\b(small|tiny|narrow|beady|little)[ ,a-z-]{0,12}eyes', [('eyes/{s}-eye-scale', -0.45)]),
    (r'almond', [('eyes/{s}-eye-height2', -0.12), ('eyes/{s}-eye-corner1-up', 0.12)]),
    (r'\b(round|doe|wide-open|innocent)[ -](shaped )?eyes', [('eyes/{s}-eye-height2', 0.18), ('eyes/{s}-eye-height3', 0.15)]),
    (r'(upturned|up-turned|slanted|cat-like|cat eyes|fox)', [('eyes/{s}-eye-corner1-up', 0.3), ('eyes/{s}-eye-corner2-down', 0.3)]),
    (r'(downturned|down-turned|droopy|puppy)', [('eyes/{s}-eye-corner1-down', 0.3), ('eyes/{s}-eye-corner2-up', 0.3)]),
    (r'(sleepy|hooded|heavy-lidded|half-lidded)', [('eyes/{s}-eye-height1', 0.15), ('eyes/{s}-eye-height2', -0.15)]),
    (r'wide-set', [('eyes/{s}-eye-trans-out', 0.3)]),
    (r'(close-set|closely set)', [('eyes/{s}-eye-trans-in', 0.3)]),
    (r'(soft )?(oval) face', [('head/head-oval', 0.2)]),
    (r'(round face|round-faced|round cheeks|chubby|plump cheeks|full cheeks|baby-faced)', [('head/head-round', 0.4), ('head/head-oval', -0.3), ('cheek/{s}-cheek-volume', 0.3)]),
    (r'heart[- ]shaped', [('chin/chin-width', -0.2), ('face_jaw_taper', 0.25), ('forehead/forehead-temple', 0.1)]),
    (r'(square|strong|sharp|angular|defined|chiseled|chiselled|firm) (jaw|jawline)', [('face_jaw_taper', -0.55), ('chin/chin-bones', 0.3), ('chin/chin-width', 0.3), ('head/head-oval', -0.2)]),
    (r'(soft|delicate|gentle|narrow) (jaw|jawline)', [('face_jaw_taper', 0.2), ('chin/chin-bones', -0.2)]),
    (r'(full|plump|lush|pouty|pouting|generous) lips', [('mouth/mouth-upperlip-volume', 0.3), ('mouth/mouth-lowerlip-volume', 0.3)]),
    (r'(thin|narrow) lips', [('mouth/mouth-upperlip-volume', -0.35), ('mouth/mouth-lowerlip-volume', -0.35)]),
    (r'(small|tiny|little|petite) mouth', [('mouth/mouth-scale-horiz', -0.3)]),
    (r'(wide|large|big) (mouth|smile)', [('mouth/mouth-scale-horiz', 0.3)]),
    (r'(small|tiny|little|petite|button|delicate|dainty) nose', [('nose/nose-scale-horiz', -0.25), ('nose/nose-scale-vert', -0.2), ('nose/nose-scale-depth', -0.25)]),
    (r'(big|large|prominent|strong|aquiline|roman|long) nose', [('nose/nose-scale-horiz', 0.25), ('nose/nose-scale-vert', 0.2), ('nose/nose-scale-depth', 0.3)]),
    (r'(high|prominent|defined|sculpted) cheekbones', [('cheek/{s}-cheek-bones', 0.3)]),
    (r'high forehead', [('forehead/forehead-scale-vert', 0.3)]),
    (r'(small|tiny|delicate|dainty|little) chin', [('chin/chin-width', -0.2), ('chin/chin-height', -0.15)]),
    (r'(strong|prominent|cleft|large) chin', [('chin/chin-prominent', 0.3), ('chin/chin-width', 0.25)]),
    (r'pointed chin', [('chin/chin-triangle', 0.3)]),
    (r'(long|narrow|slender|slim|elongated) face', [('head/head-scale-vert', 0.12), ('head/head-scale-horiz', -0.12)]),
    (r'(wide|broad) face', [('head/head-scale-horiz', 0.15)]),
]


def signed_add(weights, stem, amount):
    """add `amount` to a control that has an -incr and a -decr target (or up / down), or to a single key"""
    plus, minus = f'{stem}-incr', f'{stem}-decr'
    if any(k in weights for k in (plus, minus)) or stem.rsplit('-', 1)[-1] not in ('up', 'down', 'in', 'out'):
        if stem in ('face_jaw_taper', 'face_eyeline', 'face_chin_up', 'face_skull_up', 'face_dome'):
            weights[stem] = weights.get(stem, 0.0) + amount
            return
        net = weights.get(plus, 0.0) - weights.get(minus, 0.0) + amount
        weights[plus], weights[minus] = max(net, 0.0), max(-net, 0.0)
        if weights[plus] == 0.0:
            weights.pop(plus)
        if weights[minus] == 0.0:
            weights.pop(minus)
        return
    weights[stem] = max(weights.get(stem, 0.0) + amount, 0.0)


def prior_for(style, words='', args=None):
    """(prior weights by 'category/name' pattern, safe upper bounds by pattern) for a style and the design's words."""
    import re
    args = args or {}
    anime = PRIORS['anime']['targets']
    if style == 'anime':
        base = dict(anime)
    elif style == 'stylized':
        base = {k: round(v * 0.55, 4) for k, v in anime.items()}
    elif style == 'realistic':
        base = dict(REALISTIC)
    else:
        base = dict(PRIORS.get(style, {}).get('targets', {}))
    text = (words or '').lower()
    nudged = []
    for pattern, changes in WORDS:
        if re.search(pattern, text):
            for stem, amount in changes:
                signed_add(base, stem, amount * float(args.get('wordStrength', 1.0)))
            nudged.append(pattern)
    for key, value in (args.get('faceTargets') or {}).items():
        base[key] = float(value)
    return base, dict(SAFE)

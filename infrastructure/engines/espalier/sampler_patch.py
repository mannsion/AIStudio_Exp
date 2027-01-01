"""A build step. Espalier takes Pixal3D's sampler values from Pixal3D's own defaults and offers no way to set them; this lets a job set each one through
the environment: ESPALIER_<STAGE>_<VALUE>, as in ESPALIER_SHAPE_SLAT_GUIDANCE_STRENGTH. usage: python sampler_patch.py /opt/espalier/espalier.py"""
import re
import sys

path = sys.argv[1]
text = open(path).read()
new = '''    def sampler(stage):
        def value(name, kind):
            given = os.environ.get(f"ESPALIER_{stage.upper()}_{name.upper()}")
            return kind(given) if given not in (None, "") else defaults[f"{stage}_{name}"].default
        return {"steps": value("sampling_steps", int), "guidance_strength": value("guidance_strength", float),
                "guidance_rescale": value("guidance_rescale", float), "rescale_t": value("rescale_t", float)}
'''
if new not in text:
    found = re.findall(r'    def sampler\(stage\):\n(?:        .*\n|                .*\n)+', text)
    if len(found) != 1 or '"rescale_t"' not in found[0]:
        raise SystemExit('Espalier has changed: its sampler settings were not found')
    text = text.replace(found[0], new)
    open(path, 'w').write(text)
compile(text, path, 'exec')
print('Espalier reads its sampler values from the environment')

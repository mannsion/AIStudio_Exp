"""Exercise registered foot tools through the one-shot engine entrypoint."""
import json
import os
import subprocess
import unittest
from pathlib import Path

from PIL import Image, ImageDraw


class FootToolTests(unittest.TestCase):
    def test_registered_crop_and_alignment(self):
        input_dir, output_dir = Path('/job/in'), Path('/job/out')
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        hero = Image.new('RGB', (600, 1000), 'white')
        draw = ImageDraw.Draw(hero)
        color = (160, 100, 75)
        draw.rectangle((250, 100, 350, 480), fill=color)
        draw.rectangle((80, 250, 520, 280), fill=color)
        draw.rectangle((255, 450, 285, 910), fill=color)
        draw.rectangle((315, 450, 345, 910), fill=color)
        draw.rectangle((235, 880, 285, 940), fill=color)
        draw.rectangle((315, 880, 365, 940), fill=color)
        hero.save(input_dir / 'hero.png')
        (input_dir / 'args.json').write_text('{}')
        subprocess.run(['python', '/engine/run.py', 'footcrop'], check=True, env={**os.environ, 'OMP_NUM_THREADS': '1'})
        crop = json.loads((output_dir / 'result.json').read_text())
        self.assertEqual(set(crop['files']), {'left', 'right'})
        args = {key: crop['metrics'][key] for key in ('hero', 'left', 'right')}
        for side in ('left', 'right'):
            self.assertTrue(args[side]['available'])
            self.assertGreater(args[side]['sourcePixels'][0], 0)
            image = Image.open(output_dir / f'{side}_crop.png')
            image.save(input_dir / f'{side}_crop.png')
            image.save(input_dir / f'{side}_drawn.png')
        (input_dir / 'args.json').write_text(json.dumps(args))
        subprocess.run(['python', '/engine/run.py', 'footalign'], check=True, env={**os.environ, 'OMP_NUM_THREADS': '1'})
        aligned = json.loads((output_dir / 'result.json').read_text())
        for side in ('left', 'right'):
            self.assertTrue(aligned['metrics'][side]['kept'])
            self.assertTrue((output_dir / f'foot_{side}.png').is_file())


if __name__ == '__main__':
    unittest.main()

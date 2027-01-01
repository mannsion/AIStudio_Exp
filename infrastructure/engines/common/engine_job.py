"""What every engine's runner shares. A job is one run of one tool in a one-shot container (Conductor, server/jobs/engine.ts):
/job/in holds its inputs and args.json, /job/out what it makes, /models the model view, read-only. Progress goes out on stdout as
@@{json} lines; result.json in /job/out is what the app reads when the tool ends."""
import json
import os
import re
import shutil
import subprocess
import sys
import traceback

JOB = '/job'
IN = f'{JOB}/in'
OUT = f'{JOB}/out'
MODELS = '/models'
HF_ROOT = f'{MODELS}/people/hf'
_LOG = None


def args():
    path = f'{IN}/args.json'
    return json.load(open(path)) if os.path.exists(path) else {}


def say(stage=None, value=0, max=1, preview=None):
    """One progress line: where the tool is, and optionally a picture of it (a path under /job)."""
    line = {}
    if stage is not None:
        line.update(stage=stage, value=value, max=max)
    if preview is not None:
        line['preview'] = os.path.relpath(preview, JOB)
    print('@@' + json.dumps(line), flush=True)


def result(value):
    with open(f'{OUT}/result.json', 'w') as file:
        json.dump(value, file, indent=1)


def log(line):
    global _LOG
    if _LOG is None:
        _LOG = open(f'{OUT}/log.txt', 'a', buffering=1)
    _LOG.write(line + '\n')
    print(line, flush=True)


_PERCENT = re.compile(r'(\d{1,3})%\|')


def run(command, stage=None, env=None, cwd=None, on_line=None):
    """Runs a command to its end: its lines go to the log, tqdm bars become progress, and a failure raises with its last words."""
    say(stage, 0, 100) if stage else None
    merged = {**os.environ, **(env or {})}
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1, env=merged, cwd=cwd)
    last = []
    buffer = ''
    while True:
        chunk = process.stdout.read(1)
        if not chunk:
            break
        if chunk not in '\r\n':
            buffer += chunk
            continue
        line, buffer = buffer, ''
        if not line.strip():
            continue
        match = _PERCENT.search(line)
        if match and stage:
            say(stage, int(match.group(1)), 100)
        if on_line:
            on_line(line)
        if not match:
            log(line)
            last = (last + [line])[-60:]
    code = process.wait()
    if code != 0:
        # the real failure first: the last line naming an error that is not just this process dying of its child
        said = [line for line in last if re.search(r'\w*(Error|Exception)\b', line) and 'CalledProcessError' not in line]
        raise RuntimeError('\n'.join((said[-1:] + last[-8:])) or f'{command[0]} exited with code {code}')


def solid_of(path):
    """A picture and where its subject is: its alpha, or on plain white whatever the white flooding in from the borders does not reach."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    pixels = np.asarray(Image.open(path).convert('RGBA'))
    if pixels[..., 3].min() < 250:
        return pixels, pixels[..., 3] > 128
    # white, or the pale neutral a drawing often comes back on instead: skin that bright still has a colour of its own
    low, high = pixels[..., :3].min(axis=2), pixels[..., :3].max(axis=2)
    white = (low >= 240) | ((low >= 228) & (high.astype(np.int16) - low <= 14))
    # a soft shadow on the floor is pale and has no colour of its own: at the feet it counts as the background
    rows = np.nonzero((~white).any(axis=1))[0]
    if len(rows):
        floor = int(rows[-1] - (rows[-1] - rows[0]) * 0.1)
        colour = pixels[..., :3].astype(np.int16)
        white[floor:] |= ((colour.max(axis=2) - colour.min(axis=2) <= 16) & (colour.min(axis=2) >= 140))[floor:]
    parts, _ = ndimage.label(white)
    edge = np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))
    return pixels, ~np.isin(parts, edge[edge > 0])


def head_alpha(path, neck_share=None):
    """A hero picture with only its head left in the alpha, and where that head lies: (pixels, top, neck, first column, last column). Only what grows from the crown counts: in a T-pose the hands sit on
    the same rows as the head. `neck_share` is where the head ends, as a share of the figure's height from the crown, when the caller knows it (a mesh's head islands end there)."""
    import numpy as np
    from PIL import Image
    pixels, solid = solid_of(path)
    rows = np.nonzero(solid.any(axis=1))[0]
    bottom = int(rows[-1])
    # half of a figure's pixels lie on either side of its centre line, whatever its arms do
    at = int(np.median(np.nonzero(solid)[1]))
    band = max(2, solid.shape[1] // 200)
    top = int(np.nonzero(solid[:, at - band:at + band + 1].any(axis=1))[0][0])
    # down from the crown, the unbroken run of solid pixels around that line: the head widens, narrows at the neck, then the shoulders and arms run wide
    lefts, rights = {}, {}
    widest = narrowest = 0
    shoulders = None
    for row in range(top, bottom + 1):
        filled = np.nonzero(solid[row, at - band:at + band + 1])[0]
        if not len(filled):
            break
        start = at - band + int(filled[len(filled) // 2])
        empty = np.nonzero(~solid[row])[0]
        lefts[row] = int(empty[empty < start].max()) + 1 if (empty < start).any() else 0
        rights[row] = int(empty[empty > start].min()) - 1 if (empty > start).any() else solid.shape[1] - 1
        width = rights[row] - lefts[row] + 1
        at = (lefts[row] + rights[row]) // 2
        # the neck is a real waist under the head; the first row well past it is the shoulders
        if narrowest and narrowest < widest * 0.9:
            narrowest = min(narrowest, width)
            if width > narrowest * 1.6:
                shoulders = row
                break
        elif width >= widest:
            widest = narrowest = width
        else:
            narrowest = width
    if shoulders is None:
        shoulders = top + (bottom - top) // 4
    neck = shoulders - 1
    if neck_share is not None:
        neck = min(neck, top + int((bottom - top) * neck_share))
    head = [row for row in lefts if row <= neck]
    alpha = np.zeros(solid.shape, dtype=bool)
    for row in head:
        alpha[row, lefts[row]:rights[row] + 1] = solid[row, lefts[row]:rights[row] + 1]
    # a pale rim of the picture's white stays on what a white background was cut from
    from scipy import ndimage
    alpha = ndimage.binary_erosion(alpha, iterations=2, border_value=1)
    first, last = min(lefts[row] for row in head), max(rights[row] for row in head)
    pixels = pixels.copy()
    pixels[..., 3] = (alpha * 255).astype(np.uint8)
    return pixels, top, neck, first, last


def head_crop(path, size=1024, neck_share=None):
    """The head out of a hero picture, its background gone: a square RGBA picture for the passes that work on the head alone."""
    from PIL import Image
    pixels, top, neck, first, last = head_alpha(path, neck_share)
    center = (first + last) // 2
    half = int(max(neck - top, last - first) * 0.56)
    middle = (top + neck) // 2
    crop = Image.fromarray(pixels).crop((center - half, middle - half, center + half, middle + half))
    log(f'The head in the hero: {crop.size[0]} pixels square, crown at row {top}, neck at row {neck}')
    return crop.resize((size, size), Image.LANCZOS)


def hf_cache():
    """Weightroom keeps each Hugging Face repository as a plain folder under /models/people/hf/<org>--<repo>. Upstream code asks for them
    by name, offline: this lays a Hugging Face cache over those folders, so it finds them where it looks."""
    hub = '/tmp/hf/hub'
    os.makedirs(hub, exist_ok=True)
    os.environ['HF_HOME'] = '/tmp/hf'
    os.environ['HF_HUB_CACHE'] = hub
    os.environ['HUGGINGFACE_HUB_CACHE'] = hub
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    if not os.path.isdir(HF_ROOT):
        return
    commit = '0' * 40
    for name in os.listdir(HF_ROOT):
        repo = f'{hub}/models--{name}'
        os.makedirs(f'{repo}/refs', exist_ok=True)
        os.makedirs(f'{repo}/snapshots', exist_ok=True)
        with open(f'{repo}/refs/main', 'w') as file:
            file.write(commit)
        link = f'{repo}/snapshots/{commit}'
        if not os.path.exists(link):
            os.symlink(f'{HF_ROOT}/{name}', link)


def hf_dir(repo):
    """A repository's folder in the model view."""
    return f"{HF_ROOT}/{repo.replace('/', '--')}"


def copy(source, target):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(source, target)
    return target


def main(tools):
    """The container's entry point: the tool named on the command line, with its failure said plainly as the last log line."""
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.environ.get('HOME', '/tmp/home'), exist_ok=True)
    name = sys.argv[1] if len(sys.argv) > 1 else ''
    if name not in tools:
        print(f"Unknown tool '{name}'. This engine has: {', '.join(sorted(tools))}.", flush=True)
        sys.exit(2)
    try:
        tools[name](args())
    except Exception as error:
        traceback.print_exc()
        print(str(error) or type(error).__name__, flush=True)
        sys.exit(1)

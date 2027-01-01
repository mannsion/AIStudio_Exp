"""Watertight (research step 6): WTiVo at its 2K settings (wtivo.cpp is its method on Linux), small pieces out, an edge-collapse decimation to the face budget (0.5 to 1 M)."""
import json
import os
import time

from engine_job import IN, OUT, log, main, result, run, say


def _forward(line):
    if line.startswith('@@'):
        print(line, flush=True)


def without_ground(vertices, faces):
    """A drawing's ground shadow comes through the cut-out, and the shape step turns it into a thin plate under the feet. The plate is what is wide and has nothing standing on it: columns of the floor's grid
    whose surface never rises past a sliver. A bare foot spreads at the floor and tapers to its toes, and neither is a plate: the toes stand taller than the sliver, and the thin edge they taper to is too narrow
    to stay after an opening. What lies in the plate goes, and the contour closes the cut. Returns the faces to keep."""
    import numpy as np
    from scipy import ndimage
    y = vertices[:, 1]
    low = float(y.min())
    height = float(y.max() - low) or 1.0
    cell = height * 0.004
    sliver = low + height * 0.005
    near = y < low + height * 0.05
    where = np.floor(vertices[:, [0, 2]] / cell).astype(np.int64)
    where -= where[near].min(axis=0) - 4
    shape = tuple(where[near].max(axis=0) + 5)
    touched = np.zeros(shape, bool)
    risen = np.zeros(shape, bool)
    touched[where[near, 0], where[near, 1]] = True
    above = near & (y >= sliver)
    risen[where[above, 0], where[above, 1]] = True
    thin = ndimage.binary_closing(touched) & ~ndimage.binary_dilation(risen)
    plate = ndimage.binary_opening(thin, iterations=2)
    feet = int(risen.sum())
    log(f'Near the floor: {feet} cells of feet, {int(plate.sum())} of plate around them')
    if plate.sum() < max(12, feet * 0.03):
        return faces
    # back out to the feet, as far as it stays thin
    plate = ndimage.binary_dilation(plate, mask=ndimage.binary_closing(touched) & ~risen, iterations=3)
    centers = where[faces].mean(axis=1).astype(np.int64)
    inside = (centers[:, 0] >= 0) & (centers[:, 1] >= 0) & (centers[:, 0] < shape[0]) & (centers[:, 1] < shape[1])
    gone = np.zeros(len(faces), bool)
    gone[inside] = plate[centers[inside, 0], centers[inside, 1]] & (y[faces[inside]].max(axis=1) < sliver)
    log(f'The ground under the feet goes: {int(gone.sum())} of {len(faces)} faces')
    return faces[~gone]


def watertight(a):
    import numpy as np
    import trimesh
    start = time.time()
    say('Reading the mesh')
    source = trimesh.load(f"{IN}/{a.get('mesh', 'mesh.glb')}", force='mesh', process=False)
    points = np.asarray(source.vertices, dtype=np.float64)
    work = '/tmp/watertight'
    os.makedirs(work, exist_ok=True)
    # a surface already closed, as a refined one is now, has nothing for the contour to do but soften it
    if source.is_watertight:
        log(f'{len(source.faces)} faces, closed already: the contour is not run')
        return finish(a, source, start, work, {'proxyPoints': 0}, int(a.get('resolution', 2048)))
    kept = without_ground(points, np.asarray(source.faces, dtype=np.int64)) if a.get('removeGround', True) else np.asarray(source.faces, dtype=np.int64)
    # (only what the faces use: the tool fits its result back onto the bounds of all it is given, and points left over from the ground would stretch the figure)
    used, corners = np.unique(kept, return_inverse=True)
    points[used].tofile(f'{work}/in.v')
    corners.reshape(-1, 3).astype(np.int32).tofile(f'{work}/in.f')
    resolution = int(a.get('resolution', 2048))
    final = int(a.get('finalResolution', resolution))
    budget = int(a.get('proxyPoints', 25000000))
    fill = float(a.get('lambdaFill', 20))
    threads = max(1, (os.cpu_count() or 8) - 4)
    # the tool's own @@ lines pass straight through to the progress bar
    run(['/engine/wtivo', f'{work}/in.v', f'{work}/in.f', f'{work}/out.v', f'{work}/out.f', f'{work}/stats.json',
         str(resolution), str(final), str(budget), str(fill), str(threads)], on_line=_forward)
    v = np.fromfile(f'{work}/out.v', dtype=np.float32).reshape(-1, 3)
    f = np.fromfile(f'{work}/out.f', dtype=np.int32).reshape(-1, 3)
    mesh = trimesh.Trimesh(v, f, process=False)
    log(f'{len(f)} faces from the contour, watertight {bool(mesh.is_watertight)}')
    return finish(a, mesh, start, work, json.load(open(f'{work}/stats.json')), resolution)


def finish(a, mesh, start, work, stats, resolution):
    import numpy as np
    import trimesh
    say('Removing small pieces', 6, 7)
    pieces = mesh.split(only_watertight=False)
    total = float(sum(p.area for p in pieces)) or 1.0
    smallest = float(a.get('smallest', 0.002))
    kept = [p for p in pieces if p.area / total >= smallest] or [max(pieces, key=lambda p: p.area)]
    log(f'{len(pieces)} pieces, {len(kept)} kept')
    mesh = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    target = int(a.get('faces', 1000000))
    before = len(mesh.faces)
    if before > target:
        say('Decimating', 6, 7)
        np.asarray(mesh.vertices, dtype=np.float32).tofile(f'{work}/kept.v')
        np.asarray(mesh.faces, dtype=np.int32).tofile(f'{work}/kept.f')
        run(['/engine/wtivo', 'decimate', f'{work}/kept.v', f'{work}/kept.f', f'{work}/small.v', f'{work}/small.f', str(target)])
        mesh = trimesh.Trimesh(np.fromfile(f'{work}/small.v', dtype=np.float32).reshape(-1, 3), np.fromfile(f'{work}/small.f', dtype=np.int32).reshape(-1, 3), process=False)
    mesh.export(f'{OUT}/mesh.glb')
    check = trimesh.load(f'{OUT}/mesh.glb', force='mesh', process=True)
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {
        'faces': int(len(check.faces)), 'facesBefore': int(before), 'watertight': bool(check.is_watertight),
        'parts': len(check.split(only_watertight=False)), 'resolution': resolution, 'proxyPoints': stats['proxyPoints'], 'seconds': round(time.time() - start, 1)}})


if __name__ == '__main__':
    import gear
    main({'watertight': watertight, 'cut': gear.cut, 'fit': gear.fit})

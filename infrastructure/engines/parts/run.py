"""Hunyuan3D-Part: P3-SAM finds the parts of the mesh, X-Part completes each into a closed shape (tencent/Hunyuan3D-Part)."""
import colorsys
import os
import time

from engine_job import IN, OUT, hf_cache, hf_dir, main, result, say, log


def sheet(parts, path, size=900):
    """Front and side view of the parts, each in its own colour, painted on the CPU (far faces first)."""
    import numpy as np
    from PIL import Image, ImageDraw
    allv = np.concatenate([np.asarray(m.vertices) for m in parts])
    lo, hi = allv.min(0), allv.max(0)
    height = max(hi[1] - lo[1], 1e-6)
    scale = size * 0.92 / height
    image = Image.new('RGB', (size * 2, size), (235, 235, 235))
    draw = ImageDraw.Draw(image)
    colors = [tuple(int(255 * c) for c in colorsys.hsv_to_rgb((i * 0.61803) % 1.0, 0.65, 0.95)) for i in range(len(parts))]
    for view in range(2):  # 0 front (camera on +z), 1 side (camera on +x)
        horizontal = (lambda v: v[:, 0]) if view == 0 else (lambda v: -v[:, 2])
        depth_of = (lambda v: v[:, 2]) if view == 0 else (lambda v: v[:, 0])
        view_dir = np.array([0.0, 0.0, 1.0]) if view == 0 else np.array([1.0, 0.0, 0.0])
        mid = (horizontal(allv).min() + horizontal(allv).max()) / 2
        tris, depth, shade, tint = [], [], [], []
        for i, m in enumerate(parts):
            v = np.asarray(m.vertices, dtype=np.float64)
            f = np.asarray(m.faces)
            x = (horizontal(v) - mid) * scale + size / 2 + view * size
            y = size * 0.96 - (v[:, 1] - lo[1]) * scale
            tris.append(np.stack([x[f], y[f]], -1))
            depth.append(depth_of(v)[f].mean(1))
            shade.append(np.abs(m.face_normals @ view_dir))
            tint.append(np.full(len(f), i))
        tris, depth, shade, tint = (np.concatenate(a) for a in (tris, depth, shade, tint))
        for k in np.argsort(depth):
            base = colors[tint[k]]
            light = 0.4 + 0.6 * float(shade[k])
            draw.polygon([tuple(p) for p in tris[k]], fill=tuple(int(c * light) for c in base))
    image.save(path, quality=90)


def parts(a):
    import numpy as np
    import torch
    import trimesh
    started = time.time()
    seed = int(a.get('seed', 0))
    steps = int(a.get('steps', 50))
    octree = int(a.get('octreeResolution', 512))
    path = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    if not os.path.exists(path):
        result({'ok': False, 'error': f"No mesh to split: {os.path.basename(path)} is missing from the inputs. Give the step a mesh.glb."})
        return
    hf_cache()
    # Sonata, the backbone of P3-SAM (patched into P3-SAM/model.py by the Dockerfile).
    os.environ['SONATA_CKPT'] = f"{hf_dir('facebook/sonata')}/sonata.pth"
    from partgen.partformer_pipeline import PartFormerPipeline

    say('Loading P3-SAM and X-Part', 0, 100)
    torch.manual_seed(seed)
    np.random.seed(seed)
    pipeline = PartFormerPipeline.from_pretrained(model_path=hf_dir('tencent/Hunyuan3D-Part'), verbose=False)
    pipeline.to(device='cuda', dtype=torch.float32)

    say('Splitting into parts, then completing them', 0, steps)

    def tick(step, t, outputs):
        say('Completing the parts', step + 1, steps)

    scene, _ = pipeline(mesh_path=path, seed=seed, num_inference_steps=steps, octree_resolution=octree, output_type='trimesh',
                        callback=tick, callback_steps=1)
    out = trimesh.Scene()
    kept = []
    for index, geometry in enumerate(scene.geometry.values()):
        if len(geometry.faces) == 0:
            continue
        # plain geometry: the random colours the pipeline paints on each part stay out of the file
        part = trimesh.Trimesh(np.asarray(geometry.vertices), np.asarray(geometry.faces), process=False)
        out.add_geometry(part, geom_name=f'part_{len(kept):02d}', node_name=f'part_{len(kept):02d}')
        kept.append(part)
    if not kept:
        result({'ok': False, 'error': 'P3-SAM found no parts in this mesh. Check that it is one clean standing person.'})
        return
    say('Writing the parts', 0, 1)
    out.export(f'{OUT}/mesh.glb')
    files = {'mesh': 'mesh.glb'}
    try:
        sheet(kept, f'{OUT}/sheet.jpg')
        files['sheet'] = 'sheet.jpg'
        say(preview=f'{OUT}/sheet.jpg')
    except Exception as error:
        log(f'sheet skipped: {error}')
    result({'files': files, 'metrics': {
        'parts': len(kept), 'faces': int(sum(len(p.faces) for p in kept)), 'seed': seed, 'steps': steps, 'octreeResolution': octree,
        'seconds': round(time.time() - started, 1), 'vramPeakGb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}})


if __name__ == '__main__':
    main({'parts': parts})

"""Measure every adult subject (18–80 y, sex recorded) of the unpacked TotalSegmentator v2 segmentations and aggregate
mean, sd and n by sex into `aistudio.derived.totalseg/1`.

A bone within two voxels of the scan boundary or of voxels with no tissue (CT at or below -1000 HU: padding, outside the
reconstruction circle, air) is incomplete and skipped for whole-bone measures; an articular head is kept when no such
voxel lies within its sphere plus 3 mm, so heads come from truncated femurs and humeri too. Paired bones
give one value per subject (the mean of the sides measured), so n counts subjects. Each measure's values per sex are
trimmed to median ± 3.5 robust sd (1.4826 MAD) before mean and sd, which drops segmentation failures. Per-subject
results are cached as JSON, so an interrupted run resumes."""
import csv
import gzip
import threading
import zipfile
import datetime
import json
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import measure as M

SPINE = [f"C{i}" for i in range(3, 8)] + [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]
SIDES = ("left", "right")
MARGIN = 2
OUTSIDE_HU = -1000
MIN_VOXELS = 50
# Above T6 the labels of neighbouring vertebrae meet across the disc at 1.5 mm voxels (central gaps of about 1 mm), so
# no disc height is derived there.
NO_DISC = {f"vertebra_{lv}.disc_below_height" for lv in SPINE[:SPINE.index("T6")]}

DEFS = {
    "max_length": "extent along the first principal axis of the voxel mask (Martin 1 analogue: between planes perpendicular to the long axis)",
    "ap_20": "AP extent of the cross-section (slab ±0.75 voxel) at 20 % of max length from the proximal end, AP = world anterior ⊥ bone axis",
    "ml_20": "ML extent of the cross-section at 20 % of max length from the proximal end",
    "ap_50": "AP extent of the midshaft cross-section", "ml_50": "ML extent of the midshaft cross-section",
    "ap_80": "AP extent of the cross-section at 80 % from the proximal end", "ml_80": "ML extent of the cross-section at 80 % from the proximal end",
    "proximal_breadth": "ML extent of the proximal 10 % of the bone",
    "distal_breadth": "ML extent of the distal 10 % of the bone (femur: bicondylar breadth; humerus: biepicondylar breadth)",
    "head_diameter": "RANSAC + least-squares sphere fit to the marching-cubes surface of the superior 70 mm; diameter of the fitted sphere",
    "acetabulum_diameter": "sphere fit to the hip bone's surface in a shell from 2 mm inside to 8 mm outside the same side's fitted femoral head (subchondral bone of the socket, not the rim)",
    "anterior_height": "vertebral body SI extent, midsagittal (±3 mm) anterior strip (12 % of body depth, ≥ 3 mm), in the frame of the spine tangent (neighbouring body centroids, S1 included)",
    "posterior_height": "vertebral body SI extent, midsagittal posterior strip (12 % of depth, ≥ 3 mm) in front of the canal",
    "body_depth": "vertebral body AP extent on the midsagittal slab (anterior surface to posterior wall)",
    "upper_endplate_width": "largest ML width of the body (central 70 % of depth, gap-free run through the midline) over the slices in the upper 5–35 % of midsagittal body height (not given for C3–C7, whose uncinate and transverse processes join the upper body without a gap at 1.5 mm)",
    "lower_endplate_width": "largest ML width of the body (as above) over the slices in the lower 5–35 % of midsagittal body height",
    "upper_endplate_depth": "largest midsagittal AP depth of the body over the slices in the upper 5–35 % of its midsagittal height",
    "lower_endplate_depth": "largest midsagittal AP depth of the body over the slices in the lower 5–35 % of its midsagittal height",
    "total_width": "ML extent of the whole vertebra (transverse processes)",
    "total_depth": "AP extent of the whole vertebra (body front to spinous tip)",
    "disc_below_height": "central disc height to the next caudal level: empty gap along the line between the two body centroids within 4 mm of it; a lower bound, since label boundaries sit about a voxel into the disc; T6–L4 only (above T6 neighbouring labels meet across the disc)",
    "centroid_to_below": "distance between this body's centroid and the next caudal body's centroid (body plus disc)",
    "arc_length": "longest geodesic through the 3D skeleton of the bony rib (cartilage excluded), smoothed, ends extended by the surface distance",
    "chord": "straight distance between the two extended ends of the rib's arc",
    "length": "extent along the first principal axis",
    "breadth": "extent along the second principal axis",
    "height": "extent along the first principal axis (scapula: superior angle to inferior angle, acromion included; hip bone: iliac crest to ischial tuberosity)",
    "iliac_breadth": "largest distance between two voxels of the hip bone above its centroid along its first principal axis (ASIS to PSIS)",
    "bicristal_breadth": "ML (world x) extent of both hip bones together",
    "hip_center_distance": "distance between the two fitted femoral head centres",
    "humeral_head_center_distance": "distance between the two fitted humeral head centres",
}


def load(path: Path):
    import nibabel as nib
    img = nib.load(str(path))
    return np.asanyarray(img.dataobj) != 0, img.affine


def crop(mask, affine, outside):
    """Bounding box of the mask padded by one voxel, its affine, whether the bone is cut off, and the mm positions of
    its cut voxels: those within MARGIN voxels of a face of the volume or of `outside` (no data: padding, the
    reconstruction circle, air), which a complete bone never borders since soft tissue wraps it."""
    idx = np.argwhere(mask)
    if len(idx) < MIN_VOXELS:
        return None
    lo = np.maximum(idx.min(axis=0) - 1, 0)
    hi = np.minimum(idx.max(axis=0) + 2, mask.shape)
    m = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    a = affine.copy()
    a[:3, 3] = affine[:3, :3] @ lo + affine[:3, 3]
    wlo = np.maximum(lo - MARGIN, 0)
    whi = np.minimum(hi + MARGIN, mask.shape)
    near = ndimage.binary_dilation(outside[wlo[0]:whi[0], wlo[1]:whi[1], wlo[2]:whi[2]], iterations=MARGIN)
    near = near[lo[0] - wlo[0]:lo[0] - wlo[0] + m.shape[0], lo[1] - wlo[1]:lo[1] - wlo[1] + m.shape[1],
                lo[2] - wlo[2]:lo[2] - wlo[2] + m.shape[2]]
    full = np.argwhere(m) + lo
    face = (full <= MARGIN).any(axis=1) | (full >= np.array(mask.shape) - 1 - MARGIN).any(axis=1)
    rel = full - lo
    edge = face | near[rel[:, 0], rel[:, 1], rel[:, 2]]
    return m, a, bool(edge.any()), M.to_mm(rel[edge].astype(float), a)


def head_clear(edge, center, radius) -> bool:
    """No cut voxel lies within the head's sphere plus 3 mm."""
    return len(edge) == 0 or bool((np.linalg.norm(edge - np.asarray(center), axis=1) > radius + 3.0).all())


def head(m, a, edge, rmin, rmax):
    h = M.articular_head(m, a, rmin=rmin, rmax=rmax)
    if h is None:
        return None
    r = h["diameter"] / 2
    s = float(M.spacing(a).max())
    if h["inliers"] < 0.25 * 4 * np.pi * r * r / (s * s):
        return None
    return h if head_clear(edge, h["center"], r) else None


def subject(folder: Path, ct: np.ndarray) -> dict:
    """Every measure of one subject: {"<bone>.<measure>": value} with paired bones per side in "<bone>.<side>".
    `ct` is the subject's CT in Hounsfield units on the segmentations' grid; at or below OUTSIDE_HU is no tissue."""
    cache = {}
    outside = ct <= OUTSIDE_HU

    def get(name):
        if name not in cache:
            f = folder / f"{name}.nii.gz"
            if f.exists():
                mask, aff = load(f)
                if mask.shape != outside.shape:
                    raise ValueError(f"{name} grid {mask.shape} differs from the CT {outside.shape}")
                cache[name] = crop(mask, aff, outside)
            else:
                cache[name] = None
        return cache[name]

    out = {}
    put = out.__setitem__

    bodies = {}
    for lv in SPINE:
        g = get(f"vertebrae_{lv}")
        if g and not g[2]:
            b = M.vertebral_body(g[0], g[1])
            if b:
                bodies[lv] = b
    g = get("vertebrae_S1")
    if g and not g[2]:
        s1 = M.vertebral_body(g[0], g[1])
        if s1:
            bodies["S1"] = s1
    chain = SPINE + ["S1"]
    present = [lv for lv in SPINE if lv in bodies]
    refined = {}
    for lv in present:
        k = chain.index(lv)
        up = bodies.get(chain[k - 1]) if k > 0 else None
        dn = bodies.get(chain[k + 1])
        ends = [x for x in (up, dn) if x]
        if up and dn:
            axis = np.subtract(up["body_centroid"], dn["body_centroid"])
        elif up:
            axis = np.subtract(up["body_centroid"], bodies[lv]["body_centroid"])
        elif dn:
            axis = np.subtract(bodies[lv]["body_centroid"], dn["body_centroid"])
        else:
            axis = M.S
        g = get(f"vertebrae_{lv}")
        b = M.vertebral_body(g[0], g[1], axis=axis) if ends else bodies[lv]
        if b:
            refined[lv] = b
            for key in ("anterior_height", "posterior_height", "body_depth", "upper_endplate_width",
                        "lower_endplate_width", "upper_endplate_depth", "lower_endplate_depth", "total_width",
                        "total_depth"):
                if not (lv.startswith("C") and key == "upper_endplate_width"):
                    put(f"vertebra_{lv}.{key}", b[key])
    for k, lv in enumerate(SPINE[:-1]):
        nx = SPINE[k + 1]
        if lv in refined and nx in refined:
            d = M.disc_height(refined[lv]["body_points"], refined[nx]["body_points"], get(f"vertebrae_{lv}")[1])
            if d is not None and d > 0:
                put(f"vertebra_{lv}.disc_below_height", d)
            put(f"vertebra_{lv}.centroid_to_below", M.chord(refined[lv]["body_centroid"], refined[nx]["body_centroid"]))

    for i in range(1, 13):
        for side in SIDES:
            g = get(f"rib_{side}_{i}")
            if g and not g[2]:
                r = M.curve_arc(g[0], g[1])
                if r and r["component_fraction"] >= 0.97:
                    put(f"rib_{i}.{side}.arc_length", r["arc_length"])
                    put(f"rib_{i}.{side}.chord", r["chord"])

    for name in ("sternum", "sacrum"):
        g = get(name)
        if g and not g[2]:
            pe = M.principal_extents(g[0], g[1])
            put(f"{name}.length", pe["length"])
            put(f"{name}.breadth", pe["breadth"])

    for side in SIDES:
        g = get(f"clavicula_{side}")
        if g and not g[2]:
            put(f"clavicle.{side}.max_length", M.principal_extents(g[0], g[1])["length"])
        g = get(f"scapula_{side}")
        if g and not g[2]:
            pe = M.principal_extents(g[0], g[1])
            put(f"scapula.{side}.height", pe["length"])
            put(f"scapula.{side}.breadth", pe["breadth"])

    heads = {}
    for bone, rmin, rmax in (("femur", 15.0, 32.0), ("humerus", 14.0, 30.0)):
        for side in SIDES:
            g = get(f"{bone}_{side}")
            if not g:
                continue
            h = head(g[0], g[1], g[3], rmin, rmax)
            if h:
                heads[(bone, side)] = h
                put(f"{bone}.{side}.head_diameter", h["diameter"])
            if not g[2]:
                lb = M.long_bone(g[0], g[1])
                for key in ("max_length", "ap_20", "ml_20", "ap_50", "ml_50", "ap_80", "ml_80", "proximal_breadth",
                            "distal_breadth"):
                    put(f"{bone}.{side}.{key}", lb[key])

    hips = []
    for side in SIDES:
        g = get(f"hip_{side}")
        if not g or g[2]:
            continue
        hips.append(M.points(g[0], g[1]))
        hb = M.hip_bone(g[0], g[1])
        put(f"hip.{side}.height", hb["height"])
        put(f"hip.{side}.iliac_breadth", hb["iliac_breadth"])
        fh = heads.get(("femur", side))
        if fh:
            s = M.socket(g[0], g[1], fh["center"], fh["diameter"] / 2)
            if s:
                put(f"hip.{side}.acetabulum_diameter", s["diameter"])
    if len(hips) == 2:
        put("pelvis.bicristal_breadth", M.extent(np.vstack(hips), M.R, get("hip_left")[1]))
    for bone, key in (("femur", "pelvis.hip_center_distance"), ("humerus", "shoulder.humeral_head_center_distance")):
        if (bone, "left") in heads and (bone, "right") in heads:
            put(key, M.chord(heads[(bone, "left")]["center"], heads[(bone, "right")]["center"]))
    return {k: round(float(v), 2) for k, v in out.items()}


def per_subject(values: dict) -> dict:
    """Collapse "<bone>.<side>.<measure>" to "<bone>.<measure>" by the mean of the sides measured."""
    acc = {}
    for k, v in values.items():
        parts = k.split(".")
        if len(parts) == 3 and parts[1] in SIDES:
            k = f"{parts[0]}.{parts[2]}"
        acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def summarize(xs) -> list | None:
    x = np.asarray(xs, dtype=float)
    if len(x) < 3:
        return None
    med = np.median(x)
    rsd = 1.4826 * np.median(np.abs(x - med))
    if rsd > 0:
        x = x[np.abs(x - med) <= 3.5 * rsd]
    if len(x) < 3:
        return None
    return [round(float(x.mean()), 1), round(float(x.std(ddof=1)), 1), int(len(x))]


def adults(meta: Path) -> dict:
    """{image_id: (sex "F"|"M", age)} for subjects aged 18–80 with a recorded sex."""
    out = {}
    with meta.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            try:
                age = float(row.get("age") or "nan")
            except ValueError:
                continue
            sex = (row.get("gender") or "").strip().lower()
            if 18 <= age <= 80 and sex in ("f", "m"):
                out[row["image_id"]] = (sex.upper(), age)
    return out


def ct_reader(archive: Path):
    """A thread-safe reader of `<subject>/ct.nii.gz` straight from the dataset zip (one handle per thread)."""
    import nibabel as nib
    local = threading.local()

    def read(sid):
        if not hasattr(local, "z"):
            local.z = zipfile.ZipFile(archive)
        names = [n for n in (f"{sid}/ct.nii.gz", f"Totalsegmentator_dataset_v201/{sid}/ct.nii.gz") if n in local.z.NameToInfo]
        img = nib.Nifti1Image.from_bytes(gzip.decompress(local.z.read(names[0])))
        return np.asanyarray(img.dataobj)

    return read


def run(data: Path, out: Path, cache: Path, archive: Path, limit: int = 0, threads: int = 5) -> dict:
    people = adults(data / "meta.csv")
    ids = sorted(i for i in people if (data / i).is_dir())
    if limit:
        ids = ids[:limit]
    cache.mkdir(parents=True, exist_ok=True)
    read_ct = ct_reader(archive)

    def one(sid):
        f = cache / f"{sid}.json"
        if f.exists():
            return sid, json.loads(f.read_text())
        try:
            v = subject(data / sid, read_ct(sid))
        except Exception:
            v = {"_error": traceback.format_exc(limit=3)}
        f.write_text(json.dumps(v))
        return sid, v

    results = {}
    with ThreadPoolExecutor(max(1, threads)) as pool:
        for n, (sid, v) in enumerate(pool.map(one, ids), 1):
            results[sid] = v
            if n % 50 == 0:
                print(f"{n} / {len(ids)} subjects", flush=True)
    by_sex = {"F": {}, "M": {}}
    used = {"F": [], "M": []}
    errors = 0
    for sid, v in results.items():
        if "_error" in v:
            errors += 1
            continue
        sex, age = people[sid]
        used[sex].append(age)
        for k, x in per_subject(v).items():
            if k in NO_DISC:
                continue
            by_sex[sex].setdefault(k, []).append(x)
    measures = {}
    for k in sorted(set(by_sex["F"]) | set(by_sex["M"])):
        f, m = summarize(by_sex["F"].get(k, [])), summarize(by_sex["M"].get(k, []))
        if f is None and m is None:
            continue
        measures[k] = {"F": f, "M": m, "definition": DEFS[k.split(".")[1]]}
    doc = {
        "schema": "aistudio.derived.totalseg/1",
        "source": "TotalSegmentator v2 (Wasserthal et al. 2023), CC BY 4.0, Zenodo 10047292",
        "derived": datetime.date.today().isoformat(),
        "method": {
            "data": "Totalsegmentator_dataset_v201.zip: ground-truth segmentation masks (NIfTI, RAS+ affine) and meta.csv; the CT is read only to find where the field of view ends",
            "subjects": {s: {"n": len(a), "age_mean": round(float(np.mean(a)), 1) if a else None} for s, a in used.items()},
            "subjects_failed": errors,
            "inclusion": "age 18–80 with recorded sex; all scanners, institutes and pathologies in meta.csv",
            "completeness": "whole-bone measures skip any bone whose mask comes within 2 voxels (3 mm) of a face of the scan volume or of a CT voxel at or below -1000 HU (padding, outside the reconstruction circle, air); articular heads need no such voxel within the sphere + 3 mm and at least 25 % of the sphere's area as inliers",
            "pairing": "paired bones: the mean of the sides measured, one value per subject; n counts subjects",
            "robustness": "per measure and sex, values beyond median ± 3.5 × 1.4826 MAD are dropped before mean and sd (sample sd)",
            "units": "mm; [mean, sd, n]; voxel extents include one voxel footprint (dataset voxels are 1.5 mm)",
            "tool": "infrastructure/anatomy/tools/totalseg (measure.py definitions, tests/test_totalseg_measure.py)",
        },
        "measures": measures,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(measures)} measures from {len(used['F'])} F + {len(used['M'])} M subjects -> {out}")
    return doc
